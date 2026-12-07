//! Persistent context for the checked Futhark 0.28 server protocol.
//!
//! The server keeps source variables in the backend across calls. Binary
//! arrays cross the local process boundary via private, short-lived files.
//!
//! <https://futhark.readthedocs.io/en/latest/server-protocol.html>

use super::{
    D, GaussianLpaData, GaussianLpaSpec, LpaGeneratedError as E, LpaGeneratedFit,
    LpaGeneratedSample, TYPE_F64, TYPE_U8, TYPE_U64, header,
};
use crate::modeling::gaussian_lpa::{ActiveRows, LpaCovariance, Pattern};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;

/// Cumulative work of one generated server context, not elapsed time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LpaServerWork {
    /// Uploads of an immutable row source and its masks.
    pub sources: usize,
    /// Uploads of a frequency binding over the resident source.
    pub bindings: usize,
    /// In-device transforms using the CPU-validated draw means and SDs.
    pub standardizations: usize,
    /// Fit calls completed, including all lanes in each submitted start bank.
    pub batches: usize,
}

/// Exclusive owner of a generated C or CUDA server context for one wire type.
///
/// A fit keeps rows and masks resident while swapping frequency bindings.
/// A protocol error or a malformed result invalidates the process rather than
/// permitting later candidates to reuse an uncertain binding.
pub struct LpaGeneratedServer {
    full: bool,
    transport: Option<Transport>,
}

impl LpaGeneratedServer {
    /// Starts an executable compiled with Futhark's `--server` option.
    ///
    /// `covariance` chooses the diagonal or full wire layout. Sharing versus
    /// varying covariance remains a property of each fit, not the context.
    ///
    /// # Errors
    /// Returns an error when the executable cannot start or its `fit` ABI
    /// does not accept a non-consuming call with the expected array types.
    pub fn start(executable: &Path, covariance: LpaCovariance) -> Result<Self, E> {
        let full = covariance.full();
        let mut transport = Transport::start(executable)?;
        let cov_type = if full { "[][][][]f64" } else { "[][][]f64" };
        let args = [
            "[][]f64",
            "[]u8",
            "[]u64",
            "bool",
            "i64",
            "[][]f64",
            "[][][]f64",
            cov_type,
        ];
        let output = format!("([]i64, []i64, []f64, [][]f64, [][][]f64, {cov_type})");
        if transport.command("inputs fit")? != args || transport.command("output fit")? != [output]
        {
            return Err(E::Backend(
                "generated fit ABI does not match the covariance layout".into(),
            ));
        }
        Ok(Self {
            full,
            transport: Some(transport),
        })
    }

    /// Returns work counters for a usable resident context.
    pub fn work(&self) -> Option<LpaServerWork> {
        self.transport.as_ref().map(|transport| transport.work)
    }

    /// Runs a complete start batch using resident raw observations when possible.
    ///
    /// All returned likelihoods and constrained points are separately checked
    /// on the host. A lane rejected by that check is not a converged start.
    ///
    /// # Errors
    /// Rejects inconsistent input shapes, wrong wire types, malformed results
    /// or communication failures. After a transport/response error, create
    /// a fresh context and rebind before retrying an uncommitted batch.
    pub fn fit(
        &mut self,
        sample: &LpaGeneratedSample<'_>,
        spec: GaussianLpaSpec,
        starts: &[&[f64]],
        cap: usize,
    ) -> Result<Vec<LpaGeneratedFit>, E> {
        if spec.covariance.full() != self.full {
            return Err(E::InvalidBatch);
        }
        let arguments = sample.arguments(spec, starts, cap)?;
        let mut transport = self
            .transport
            .take()
            .ok_or_else(|| E::Backend("server requires a fresh context".into()))?;
        transport.bind(sample)?;
        let result = transport.fit(&arguments, self.full)?;
        let fits = sample.results(spec, starts.len(), cap, &result)?;
        transport.work.batches += 1;
        self.transport = Some(transport);
        Ok(fits)
    }
}

struct Transport {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    scratch: tempfile::TempDir,
    source: Option<Arc<[Pattern]>>,
    frequencies: Option<Arc<[ActiveRows]>>,
    scaled_source: Option<Arc<[Pattern]>>,
    work: LpaServerWork,
}

impl Transport {
    fn start(executable: &Path) -> Result<Self, E> {
        let path = executable.canonicalize()?;
        let scratch = tempfile::Builder::new()
            .prefix("alkat-lpa-server-")
            .tempdir()?;
        let mut child = Command::new(path)
            .current_dir(scratch.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let (Some(input), Some(output)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(E::Response);
        };
        let mut transport = Self {
            child,
            input,
            output: BufReader::new(output),
            scratch,
            source: None,
            frequencies: None,
            scaled_source: None,
            work: LpaServerWork::default(),
        };
        // Probe before waiting for the initial ready marker. A one-shot
        // executable would otherwise wait for its first input while the
        // host waits for a marker that the executable will never send.
        writeln!(transport.input, "entry_points")?;
        transport.input.flush()?;
        if !reply(&mut transport.output)?.is_empty()
            || !reply(&mut transport.output)?
                .iter()
                .any(|entry| entry == "fit")
        {
            return Err(E::Response);
        }
        Ok(transport)
    }

    fn command(&mut self, command: &str) -> Result<Vec<String>, E> {
        writeln!(self.input, "{command}")?;
        self.input.flush()?;
        reply(&mut self.output)
    }

    fn restore(&mut self, variables: &str, data: &[u8]) -> Result<(), E> {
        let path = self.scratch.path().join("restore.bin");
        fs::write(&path, data)?;
        let response = self.command(&format!("restore restore.bin {variables}"))?;
        fs::remove_file(path)?;
        if !response.is_empty() {
            return Err(E::Response);
        }
        Ok(())
    }

    fn bind(&mut self, sample: &LpaGeneratedSample<'_>) -> Result<(), E> {
        let raw = sample.raw;
        let same_source = self
            .source
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, &raw.patterns));
        let same_frequencies =
            same_source && same_arc(self.frequencies.as_ref(), raw.active.as_ref());
        let new_scaled_source = sample.standardization.map(|_| &sample.data.patterns);
        if self.scaled_source.is_some()
            && (!same_frequencies || !same_arc(self.scaled_source.as_ref(), new_scaled_source))
        {
            self.command("free scaled")?;
            self.scaled_source = None;
        }
        if !same_frequencies && self.source.is_some() {
            self.command("free freq")?;
        }
        if !same_source {
            if self.source.is_some() {
                self.command("free rows masks")?;
            }
            self.restore("rows [][]f64 masks []u8", &pack_source(raw))?;
            self.work.sources += 1;
            self.source = Some(Arc::clone(&raw.patterns));
        }
        if !same_frequencies {
            self.restore("freq []u64", &pack_frequencies(raw))?;
            self.work.bindings += 1;
            self.frequencies = raw.active.clone();
        }
        if let Some(scale) = sample.standardization
            && self.scaled_source.is_none()
        {
            let mut params = Vec::new();
            for vector in [scale.centers(), scale.scales()] {
                header(&mut params, TYPE_F64, &[D]);
                super::push_floats(&mut params, vector);
            }
            self.restore("centers []f64 scales []f64", &params)?;
            self.command("call scale_rows scaled rows masks freq centers scales")?;
            self.command("free centers scales")?;
            self.work.standardizations += 1;
            self.scaled_source = Some(Arc::clone(&sample.data.patterns));
        }
        Ok(())
    }

    fn fit(&mut self, arguments: &[u8], full: bool) -> Result<Vec<u8>, E> {
        let covariance = if full { "[][][][]f64" } else { "[][][]f64" };
        self.restore(
            &format!("shared bool cap i64 weights [][]f64 means [][][]f64 covariance {covariance}"),
            arguments,
        )?;
        let rows = if self.scaled_source.is_some() {
            "scaled"
        } else {
            "rows"
        };
        self.command(&format!(
            "call fit result {rows} masks freq shared cap weights means covariance"
        ))?;
        self.command("store result.bin result")?;
        let path = self.scratch.path().join("result.bin");
        // The fit output is smaller than the input (it omits the two
        // scalars), apart from status/iteration/likelihood arrays per lane.
        // Limit bytes before decoding any server-owned arrays.
        let max_bytes = arguments.len().saturating_mul(2).saturating_add(512);
        let mut bytes = Vec::new();
        File::open(&path)?
            .take((max_bytes as u64).saturating_add(1))
            .read_to_end(&mut bytes)?;
        fs::remove_file(path)?;
        self.command("free result shared cap weights means covariance")?;
        if bytes.len() > max_bytes {
            return Err(E::Response);
        }
        Ok(bytes)
    }
}

impl Drop for Transport {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn same_arc<T: ?Sized>(a: Option<&Arc<T>>, b: Option<&Arc<T>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

fn reply(input: &mut impl BufRead) -> Result<Vec<String>, E> {
    let mut lines = Vec::new();
    let mut failed = false;
    for _ in 0..64 {
        let mut line = String::new();
        input.take(4096).read_line(&mut line)?;
        if !line.ends_with('\n') {
            return Err(E::Response);
        }
        let line = line.trim_end_matches(['\r', '\n']);
        match line {
            "%%% OK" if failed => return Err(E::Backend(lines.join("\n"))),
            "%%% OK" => return Ok(lines),
            "%%% FAILURE" => failed = true,
            other => lines.push(other.to_owned()),
        }
    }
    Err(E::Response)
}

fn pack_source(raw: &GaussianLpaData) -> Vec<u8> {
    let n: usize = raw.patterns.iter().map(|p| p.source_indices.len()).sum();
    let mut source = Vec::with_capacity(n * (D * 8 + 1) + 38);
    header(&mut source, TYPE_F64, &[n, D]);
    for pattern in raw.patterns.iter() {
        for (row, _) in pattern.observations(None) {
            let mut packed = [0.; D];
            for (&column, &value) in pattern.columns.iter().zip(row) {
                packed[column] = value;
            }
            super::push_floats(&mut source, &packed);
        }
    }
    header(&mut source, TYPE_U8, &[n]);
    for pattern in raw.patterns.iter() {
        let mask: u8 = pattern.columns.iter().fold(0, |mask, &i| mask | (1 << i));
        source.extend(std::iter::repeat_n(mask, pattern.source_indices.len()));
    }
    source
}

fn pack_frequencies(raw: &GaussianLpaData) -> Vec<u8> {
    let n: usize = raw.patterns.iter().map(|p| p.source_indices.len()).sum();
    let mut result = Vec::with_capacity(n * 8 + 15);
    header(&mut result, TYPE_U64, &[n]);
    for (index, pattern) in raw.patterns.iter().enumerate() {
        let count = pattern.source_indices.len();
        if let Some(active) = &raw.active {
            let mut active = active[index].iter().peekable();
            for row in 0..count {
                let weight = if active.peek().is_some_and(|&&entry| entry.0 == row) {
                    active.next().map_or(0, |&(_, weight)| weight)
                } else {
                    0
                };
                result.extend(weight.to_le_bytes());
            }
        } else {
            for _ in 0..count {
                result.extend(1u64.to_le_bytes());
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_truncated_failed_and_oversized_replies() {
        assert_eq!(
            reply(&mut &b"runtime: 4\n%%% OK\n"[..]).unwrap(),
            ["runtime: 4"]
        );
        assert!(
            matches!(reply(&mut &b"%%% FAILURE\nmissing\n%%% OK\n"[..]), Err(E::Backend(message)) if message == "missing")
        );
        assert!(matches!(reply(&mut &b"%%% OK"[..]), Err(E::Response)));
        assert!(matches!(reply(&mut &[b'x'; 4096][..]), Err(E::Response)));
    }

    #[test]
    fn binds_frequencies_in_the_same_mask_order_as_the_source() {
        let data = GaussianLpaData::new(&[
            [Some(1.); 4],
            [Some(7.), None, None, None],
            [Some(9.); 4],
            [Some(4.), None, None, None],
        ])
        .unwrap()
        .with_frequencies(&[2, 0, 3, 5])
        .unwrap();
        assert_eq!(
            super::super::read_array(&mut pack_frequencies(&data).as_slice(), TYPE_U64, &[4])
                .unwrap(),
            [0u64, 5, 2, 3].map(u64::to_le_bytes),
        );
        assert!(pack_source(&data).ends_with(&[1, 1, 15, 15]));
    }
}
