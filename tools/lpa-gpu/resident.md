# Persistent generated Gaussian mixture servers

Build diagonal and full servers with the same tested Futhark toolchain.
Generated C implements the same server protocol and can be used without
an accelerator.

```sh
bash tools/lpa-gpu/build.sh c-server target/lpa-gpu/diag diagonal
bash tools/lpa-gpu/build.sh c-server target/lpa-gpu/full full
```

Use `cuda-server` for CUDA builds. The [kernel guide](README.md) lists the
binary input and output contracts and independent numerical tests.

A server process owns its Futhark context. A source change uploads observations
and masks. A new weighted binding supplies aligned integer frequencies.
The `scale_rows` entry transforms the resident rows using the supplied
centers and scales. Zero-frequency rows remain in the binding and contribute
zero to fitted summaries. Source rows, frequencies and output lanes follow
the caller's declared order.

The Rust adapter verifies the server's types on connection, supplies each
batch of initial points and reads its results in lane order. A malformed
response invalidates the process. Reuse a context only with verified bindings.
For accepted terminal points, callers can independently check likelihood
and optimizer-chart score using the CPU objective before accepting a fit.

Use separate cold and warm timings. Record setup and upload costs, transfer
of starting points and terminal values, device work and independent host
checks. See the [generated kernel adapter](../../crates/alkat-distributions/src/modeling/gaussian_lpa/generated.rs).
