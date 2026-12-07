#!/usr/bin/env python3
"""Serial fresh-process native posterior benchmark; every failure is retained.

Run in the repository's lock-pinned Nix stable shell. Compilation is a separate
step. Use fresh output directories; timings include startup and engine-specific
storage. Counts/timing instrumentation is explicit and costs are not subtracted.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time
import re
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
CASES = dict(mean="mean", linear="linear", logistic="logistic",
             linear_large="linear", logistic_large="logistic", funnel="funnel",
             schools="schools", schools_nc="schools_nc", covariance="covariance", radon="radon")
DIMENSIONS = dict(mean=2, linear=9, logistic=8, linear_large=9, logistic_large=8, funnel=9,
                  schools=10, schools_nc=10, covariance=5, radon=89)
DEFAULT_CASES = ['mean','linear','logistic','linear_large','logistic_large','funnel']


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def run_process(command, **kwargs):
    """Retain launch failures as failed child attempts, not lost journal rows."""
    try:
        return subprocess.run(command, **kwargs)
    except OSError as error:
        return subprocess.CompletedProcess(command, 127, '', f'process launch failed: {error!r}')


def run_chain_processes(commands, env, workers):
    """Bounded independent chains, preserving logical command/result order."""
    def run(command):
        return run_process(command,env=env,text=True,capture_output=True,check=False)
    if workers == 1: return [run(command) for command in commands]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run,commands))


def read_metrics(text):
    """Reject malformed/nonfinite child JSON before it can enter a journal."""
    def constant(value):
        raise ValueError(f'nonfinite JSON constant: {value}')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate metric: {key}')
            result[key] = value
        return result
    metrics = json.loads(text, parse_constant=constant, object_pairs_hook=unique)
    def validate(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('nonfinite JSON number')
        if isinstance(value, dict):
            for child in value.values(): validate(child)
        if isinstance(value, list):
            for child in value: validate(child)
    validate(metrics)
    if not isinstance(metrics, dict):
        raise ValueError('metrics must be an object')
    return metrics


def completed_run(row, chains):
    metrics = row.get('metrics', {})
    return (isinstance(metrics, dict) and row.get('success') is True and type(metrics.get('completed')) is int
            and metrics['completed'] == 1000 * chains
            and metrics.get('chains', chains) == chains
            and not metrics.get('failures')
            and finite_number(row.get('wall_seconds')) and row['wall_seconds'] > 0)


def statistical_qualification(row, plan=None):
    """Recompute eligibility from evidence, never trust a cached pass flag."""
    metrics = row.get('metrics', {})
    chains = (plan or {}).get('chains', metrics.get('chains'))
    if type(chains) is not int or chains < 2:
        return False, 'multiple chains required'
    if not completed_run(row, chains):
        return False, 'incomplete or failed run'
    dimension = DIMENSIONS.get(row.get('case'))
    diagnostics = metrics.get('diagnostics')
    per_chain = (plan or {}).get('minimum_ess_per_chain')
    minimum_ess = per_chain*chains if per_chain is not None else 100
    if (plan or {}).get('both_coordinate_spaces'):
        constrained = metrics.get('constrained_diagnostics')
        if not isinstance(constrained,list) or len(constrained)!=dimension:
            return False, 'missing constrained diagnostics'
        diagnostics = (diagnostics or []) + constrained
        dimension = 2*dimension
    if (not isinstance(diagnostics, list) or len(diagnostics) != dimension
            or metrics.get('dimension', DIMENSIONS.get(row.get('case'))) != DIMENSIONS.get(row.get('case'))):
        return False, 'missing or dimensionally incomplete diagnostics'
    for diagnostic in diagnostics:
        if not isinstance(diagnostic, dict) or not all(
                finite_number(diagnostic.get(k)) for k in ['rhat', 'bulk_ess', 'tail_ess']):
            return False, 'missing or nonfinite diagnostics'
        rhat_ok = (0 < diagnostic['rhat'] < 1.01 if per_chain is not None
                   else 0 < diagnostic['rhat'] <= 1.01)
        if not (rhat_ok and diagnostic['bulk_ess'] >= minimum_ess
                and diagnostic['tail_ess'] >= minimum_ess):
            return False, 'diagnostic thresholds failed'
    if type(metrics.get('retained_divergences')) is not int or metrics['retained_divergences'] != 0:
        return False, 'divergences or missing divergence count'
    if (plan or {}).get('posterior_qualification'):
        if chains<4: return False,'four chains required'
        reason=scientific_qualification(metrics,DIMENSIONS[row['case']],chains,dict(plan['posterior_qualification'],case=row['case']))
        if reason:return False,reason
    return True, None


def conformance_summary(manifest, report):
    """Layered admission of an existing source-bound experiment, without reruns.

    Accept the existing PosteriorDB report contract, retaining every planned
    method/case/repetition. Summary replay is not raw draw verification and a
    failed diagnostic is not proof of a particular numerical/sampler defect.
    Historical thresholds/reports are never rewritten by this new policy.
    """
    from collections import Counter
    identity = manifest.get('manifest_sha256')
    unsigned = {k: v for k, v in manifest.items() if k != 'manifest_sha256'}
    digest = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if identity != digest or report.get('manifest_sha256') != identity:
        raise ValueError('experiment manifest/report identity mismatch')
    protocol = manifest['protocol']
    cases = {c['id']: c for c in manifest['corpus']['cases']}
    selected = protocol.get('cases', list(cases))
    methods = protocol['methods']
    repetitions = protocol['repetitions']
    if (not selected or len(set(selected)) != len(selected) or not set(selected) <= cases.keys()
            or not methods or len(set(methods)) != len(methods)
            or type(repetitions) is not int or repetitions < 1):
        raise ValueError('invalid declared experiment matrix')
    expected = {(case, method, rep) for case in selected for method in methods for rep in range(repetitions)}
    observed = {}
    for row in report['rows']:
        key = (row['case'], row['method'], row['repetition'])
        if key not in expected or key in observed:
            raise ValueError('unknown or duplicate experiment job')
        observed[key] = row
    preparation = manifest['preparation']
    native = preparation.get('native', {})
    results = []
    for case, method, rep in sorted(expected):
        row = observed.get((case, method, rep))
        record = dict(case=case, method=method, repetition=rep, family=cases[case].get('family'),
                      reference_available=cases[case].get('reference_available'),
                      representation='unavailable', target='unavailable', sampling='unavailable',
                      qualified_bulk_ess_per_process_second=None)
        if row is None:
            results.append(dict(record, classification='unstarted'))
            continue
        record.update(status=row['status'], backend=row.get('backend'),
                      failure=row.get('failure'), unsupported_reason=row.get('unsupported_reason'))
        rejected = (row.get('work') or {}).get('domain_rejections')
        record['reported_domain_rejections'] = rejected if type(rejected) is int and rejected >= 0 else None
        metadata = preparation.get('models', {}).get(case, {}).get('metadata') or {}
        check = native.get('conformance', {}).get(case, {})
        # A native cross-backend check admits these points only. Standalone
        # reference engines retain their separately recorded derivative preflight.
        if check.get('status') == 'validated':
            record.update(representation='passed', target='passed', target_evidence=check)
        else:
            derivatives = metadata.get('derivative_validation', {})
            error = derivatives.get('gradient_relative_error')
            if row.get('engine') == 'stan' and finite_number(error) and 0 <= error <= 2e-6:
                record.update(representation='passed', target='reference_preflight', target_evidence=derivatives)
            elif check.get('status') in ('failed', 'error'):
                record.update(target='failed', target_evidence=check)
            elif check.get('status') == 'unsupported':
                record.update(representation='unsupported', target_evidence=check)
            elif check:
                record['target_evidence'] = check
        if record['representation'] == 'unsupported':
            record['classification'] = 'unsupported'
        elif row['status'] != 'completed':
            record['classification'] = ('target_failure' if record['target'] == 'failed' else
                'unsupported' if row['status'] == 'unsupported' else 'runtime_failure')
        elif record['target'] == 'failed':
            record['classification'] = 'target_failure'
        elif record['target'] not in ('passed', 'reference_preflight'):
            record['classification'] = 'target_unqualified'
        elif row.get('guarantee') not in ('reference', 'corrected', 'exact'):
            record['classification'] = 'method_unqualified'
        else:
            chains = row.get('chains')
            diagnostics = [row.get('diagnostics'), row.get('constrained_diagnostics')]
            available = (type(chains) is int and chains >= 4 and all(isinstance(d, dict)
                and all(finite_number(d.get(k)) for k in ('maximum_rhat','minimum_bulk_ess','minimum_tail_ess'))
                and d.get('undefined_diagnostics') == 0 for d in diagnostics)
                and type(row.get('divergences')) is int)
            if not available:
                record['classification'] = 'diagnostics_unavailable'
            elif (row['divergences'] != 0 or any(not (0 < d['maximum_rhat'] < 1.01
                    and d['minimum_bulk_ess'] >= 100*chains and d['minimum_tail_ess'] >= 100*chains)
                    for d in diagnostics)):
                record.update(sampling='failed', classification='sampling_unqualified')
            else:
                record.update(sampling='passed', classification='qualified_sampling')
                seconds = row.get('process_seconds')
                if finite_number(seconds) and seconds > 0:
                    record['qualified_bulk_ess_per_process_second'] = min(d['minimum_bulk_ess'] for d in diagnostics)/seconds
        results.append(record)
    return dict(schema_version=1, manifest_sha256=identity,
                policy=dict(chains_minimum=4, rhat_maximum_exclusive=1.01, ess_minimum_per_chain=100,
                            retained_divergences_maximum=0),
                verification='derived source-bound summary; raw draws and backend claims not independently reverified',
                limitations=['Pointwise preflight is not proof of global target equivalence or posterior exploration.',
                             'Sampling failure is not uniquely attributable to numerical stability or efficiency.',
                             'Reference-moment agreement and SBC remain separate scientific evidence.'],
                planned=len(expected), observed=len(observed),
                classifications=dict(sorted(Counter(r['classification'] for r in results).items())), rows=results)


def command_output(command):
    try:
        result = subprocess.run(command, text=True, capture_output=True, check=False)
    except OSError as error:
        return f'unavailable: {error}'
    return result.stdout.strip() if result.returncode == 0 else result.stderr.strip()


def host_metadata():
    """Describe the measurement host; never change governor or service policy."""
    def read(path):
        try:
            return path.read_text().strip()
        except OSError as error:
            return f'unavailable: {error}'
    power = Path('/sys/class/power_supply')
    return dict(hostname=platform.node(), kernel=platform.release(),
        affinity=sorted(os.sched_getaffinity(0)), load_average=list(os.getloadavg()),
        scheduler={key:os.environ[key] for key in (
            'SLURM_JOB_ID','SLURM_JOB_PARTITION','SLURM_JOB_NODELIST',
            'SLURM_CPUS_PER_TASK','SLURM_CPUS_ON_NODE','SLURM_MEM_PER_NODE') if key in os.environ},
        virtualization=command_output(['systemd-detect-virt']),
        governors={p.parent.parent.name:read(p) for p in
            Path('/sys/devices/system/cpu').glob('cpu[0-9]*/cpufreq/scaling_governor')},
        power_supplies={p.name:{name:read(p/name) for name in ['type','online','status']
            if (p/name).exists()} for p in sorted(power.iterdir())} if power.exists() else {})


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def describe(values):
    if not values:
        return None
    return dict(n=len(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values),
                stdev=statistics.stdev(values) if len(values) > 1 else None)


def functional_agreement(actual, reference, standard_errors=6.):
    """Compare explicitly mapped, finite-moment functionals with combined MCSE.

    Callers own the coordinate/functional mapping and moment-existence argument.
    This is not a convergence diagnostic or a distributional equivalence test.
    """
    if (not actual or len(actual)!=len(reference) or not finite_number(standard_errors)
            or standard_errors<=0):
        return False
    for a,b in zip(actual,reference,strict=True):
        if any(not finite_number(r.get(k)) for r in (a,b) for k in ('mean','mcse_mean')):
            return False
        if min(a['mcse_mean'],b['mcse_mean'])<0:
            return False
        allowance=standard_errors*math.hypot(a['mcse_mean'],b['mcse_mean'])+1e-10*(1+abs(b['mean']))
        if abs(a['mean']-b['mean'])>allowance:
            return False
    return True


def summarize(rows, plan=None):
    groups = {(case,engine):[] for case in plan['cases'] for engine in ['alkat','stan']} if plan else {}
    for row in rows:
        groups.setdefault((row['case'], row['engine']), []).append(row)
    result = []
    for (case, engine), group in groups.items():
        valid = [r for r in group if r['success'] and
                 (not plan or 'chains' not in plan or completed_run(r,plan['chains']))]
        eligible = [r for r in valid if statistical_qualification(r, plan)[0]]
        result.append(dict(case=case, engine=engine, planned=plan['reps'] if plan else len(group), attempted=len(group),
                           unstarted=plan['reps']-len(group) if plan else 0,
                           successful=len(valid), failed=len(group)-len(valid),
                           diagnostic_passes=len(eligible),
                           statistical_ineligible_reasons=[statistical_qualification(r, plan)[1]
                               for r in group if not statistical_qualification(r, plan)[0]],
                           timing_scope='computational completion; not statistical efficiency',
                           wall_seconds=describe([r['wall_seconds'] for r in valid]),
                           evaluations_per_second=describe([r['metrics']['evaluations']/r['wall_seconds']
                              for r in valid if isinstance(r.get('metrics', {}).get('evaluations'), int)]),
                           evaluations_per_evaluation_second=describe([r['metrics']['evaluations']/r['metrics']['evaluation_seconds']
                              for r in valid if r.get('metrics', {}).get('evaluation_seconds')]),
                           iterations_per_second=describe([r['metrics']['completed']/r['wall_seconds']
                              for r in valid if 'completed' in r.get('metrics', {})]),
                           min_bulk_ess_per_second=describe([min(d['bulk_ess'] for d in r['metrics']['diagnostics'])/r['wall_seconds']
                              for r in eligible])))
    return result


def parse_stan(paths, allow_missing_profile=False):
    steps = divergences = completed = 0
    depths = []
    phase_seconds = []
    for path in paths:
        text = path.read_text()
        lines = [l for l in text.splitlines() if l and not l.startswith('#')]
        columns = lines[0].split(',')
        if len(columns) != len(set(columns)):
            raise ValueError('duplicate Stan CSV column')
        if len(lines) - 1 != 1000:
            raise ValueError('incomplete Stan chain: expected 1000 retained draws')
        for line in lines[1:]:
            if len(line.split(',')) != len(columns):
                raise ValueError('Stan CSV row dimension mismatch')
            values = dict(zip(columns, map(float, line.split(','))))
            steps += int(values['n_leapfrog__'])
            divergences += int(values['divergent__'])
            depths.append(int(values['treedepth__']))
            completed += 1
        phase_seconds.extend(l for l in text.splitlines() if 'seconds (' in l)
    evaluations = 0
    evaluation_seconds = 0.
    available=True
    for path in paths:
        if allow_missing_profile and not path.with_suffix('.profile.csv').exists():
            available=False;continue
        with path.with_suffix('.profile.csv').open() as stream:
            for row in csv.DictReader(stream):
                if row['name'] == 'posterior':
                    evaluations += int(row['autodiff_calls'])
                    evaluation_seconds += float(row['total_time'])
    phase={label:[float(m[1]) for line in phase_seconds if (m:=re.search(r'([0-9.eE+-]+) seconds \('+label+r'\)',line))] for label in ('Warm-up','Sampling')}
    if not evaluations:available=False
    return dict(warmup_seconds_csv_inclusive=phase['Warm-up'],sampling_seconds_csv_inclusive=phase['Sampling'],completed=completed, retained_leapfrog_steps=steps,
                retained_divergences=divergences, retained_mean_depth=statistics.mean(depths),
                retained_max_depth=max(depths), phase_times_csv_inclusive=phase_seconds,
                evaluations=evaluations if available or not allow_missing_profile else None, evaluation_seconds=evaluation_seconds if available or not allow_missing_profile else None,
                missing_evaluation_reason=None if available else 'posterior profile region unavailable',
                evaluation_scope="Stan profile posterior autodiff calls; total_time includes any primal calls and excludes transform/Jacobian outside the profile")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cmdstan', type=Path, required=True)
    p.add_argument('--alkat', type=Path, default=ROOT/'target/release/alkat-stan-bench')
    p.add_argument('--stan-directory',type=Path,default=ROOT/'stan',help='prebuilt Stan executables; never rebuild during timing')
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--cases', nargs='+', choices=list(CASES), default=DEFAULT_CASES)
    p.add_argument('--reps', type=int, default=7)
    p.add_argument('--chains', type=int, default=4)
    p.add_argument('--chain-workers',type=int,default=1,help='equal CPU budget for Alkat pool and concurrent Stan chains')
    p.add_argument('--cpu', type=int)
    p.add_argument('--timed', action='store_true')
    p.add_argument('--qualify', action='store_true', help='I4.5 strict scientific/energy/depth gates, independent seeds and raw replay')
    p.add_argument('--alkat-csv', action='store_true')
    p.add_argument('--minimum-ess-per-chain',type=int)
    p.add_argument('--both-coordinate-spaces',action='store_true')
    p.add_argument('--target-acceptance',type=float,default=.8)
    args = p.parse_args()
    cholesky_covariance = os.environ.get('ALKAT_BENCH_COVARIANCE_CHOLESKY')
    if cholesky_covariance is not None and (cholesky_covariance != '1'
            or args.cases != ['covariance']
            or os.environ.get('ALKAT_BENCH_REPRESENTATION', 'block') != 'block'):
        p.error('Cholesky covariance requires value 1 and only the native covariance case')
    if (min(args.reps,args.chains) < 1 or not math.isfinite(args.target_acceptance)
            or not 0 < args.target_acceptance < 1
            or (args.minimum_ess_per_chain is not None and args.minimum_ess_per_chain<1)):
        p.error('positive reps/chains required')
    if args.qualify:
        if args.chains<4 or args.reps<7:p.error('qualification requires four chains and seven repetitions')
        if not os.environ.get('SLURM_JOB_ID'):p.error('qualification sampling requires a compute allocation')
        args.minimum_ess_per_chain=100;args.both_coordinate_spaces=True;args.alkat_csv=True
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    if not 1 <= args.chain_workers <= min(args.chains,16,len(os.sched_getaffinity(0))):
        p.error('chain workers must fit chains, allocation and the session budget (16)')
    if args.chain_workers > 1:
        os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:args.chain_workers]))
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=False)
    alkat = args.alkat.resolve()
    if not alkat.is_file() or any(not (args.stan_directory/CASES[c]).is_file() for c in args.cases):
        p.error('build Alkat and all requested Stan models before measurement')
    lock = json.loads((REPO/'flake.lock').read_text())
    manifest = dict(alkat_commit=command_output(['git','-C',str(REPO),'rev-parse','HEAD']),
                    source_diff=command_output(['git','-C',str(REPO),'diff','--binary']),
                    source_sha256={str(f.relative_to(REPO)):sha(f) for directory in [REPO/'crates',ROOT]
                        for f in directory.rglob('*') if f.is_file() and 'target' not in f.parts
                        and f.suffix in ('.rs','.toml','.py','.stan')},
                    binary_sha256=sha(alkat), cargo_lock_sha256=sha(ROOT/'Cargo.lock'),
                    stan_binary_sha256={model:sha(args.stan_directory/model) for model in set(CASES[c] for c in args.cases)},
                    pins=json.loads((ROOT/'PINNED.json').read_text()),
                    flake_lock_sha256=sha(REPO/'flake.lock'), nixpkgs=lock['nodes']['nixpkgs']['locked'],
                    cmdstan_path=str(args.cmdstan.resolve()), cmdstan_version=command_output([str(args.cmdstan/'bin/stanc'),'--version']),
                    platform=platform.platform(), machine=platform.machine(), host=host_metadata(), cpuinfo=Path('/proc/cpuinfo').read_text(),
                    affinity=sorted(os.sched_getaffinity(0)), rustc=command_output(['rustc','-vV']),
                    runtime_cxx=command_output(['g++','--version']),
                    stan_binary_compiler_comments={model:command_output(['readelf','-p','.comment',str(args.stan_directory/model)])
                        for model in set(CASES[c] for c in args.cases)},
                    flags={k:os.environ.get(k) for k in ['RUSTFLAGS','CXXFLAGS','CARGO_ENCODED_RUSTFLAGS']},
                    chains=args.chains, chain_workers=args.chain_workers, reps=args.reps, cases=args.cases,total_planned=2*args.reps*len(args.cases), warmup=1000, draws=1000, max_depth=10,
                    minimum_ess_per_chain=args.minimum_ess_per_chain,both_coordinate_spaces=args.both_coordinate_spaces,
                    target_acceptance=args.target_acceptance, step_size=0.2, data_seed=20261029, alkat_seed_bytes=[17]*32,
                    stan_seed=17, initial_free_coordinates=0, timed=args.timed,
                    storage='Alkat collects in memory, no serialization; Stan writes retained CSV (preserved). Process comparison includes this asymmetry.',
                    schedule=f'Alkat bounded pool in one process; Stan bounded concurrent chain processes; {args.chain_workers} workers, library threads=1',
                    data={c:sha(sampling_data(c)) for c in args.cases},
                    stan_data={c:sha(ROOT/'data'/f'{c}.json') for c in args.cases})
    if cholesky_covariance is not None:
        manifest['native_covariance_lowering'] = 'cholesky_normal_batch'
    if args.qualify:
        manifest.update(posterior_qualification=dict(minimum_ebfmi=.3,maximum_depth_saturations=0,reference_standard_errors=6.),
                        seed_policy='independent predeclared repetitions: byte17+rep/native and integer17+rep/Stan',
                        native_representation=os.environ.get('ALKAT_BENCH_REPRESENTATION','block'))
    (results/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    env = dict(os.environ, OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
               RAYON_NUM_THREADS='1',STAN_NUM_THREADS='1',ALKAT_BENCH_CHAINS=str(args.chains),
               ALKAT_BENCH_TARGET_ACCEPT=str(args.target_acceptance))
    env['ALKAT_BENCH_CHAIN_THREADS']=str(args.chain_workers)
    if args.timed:
        env['ALKAT_BENCH_TIMED'] = '1'
    rows = []
    (results/'summary.json').write_text(json.dumps(summarize(rows,manifest),indent=2)+'\n')
    with (results/'records.jsonl').open('x') as output:
        for case in args.cases:
            model = CASES[case]
            for rep in range(args.reps):
                for engine in (('alkat','stan') if rep%2==0 else ('stan','alkat')):
                    label = f'{case}-{rep}-{engine}'
                    commands = [[str(alkat),model,str(sampling_data(case))]]
                    paths = []
                    if engine == 'stan':
                        commands = []
                        for chain in range(args.chains):
                            path = results/f'{label}-{chain}.csv'
                            paths.append(path)
                            commands.append([str(args.stan_directory/model),'sample','num_warmup=1000','num_samples=1000',
                                'adapt',f'delta={args.target_acceptance}','algorithm=hmc','engine=nuts','max_depth=10',
                                'metric=diag_e','stepsize=0.2','data',f'file={ROOT/"data"/f"{case}.json"}',
                                'random',f'seed={17+rep if args.qualify else 17}',f'id={chain+1}','init=0','output',f'file={path}',f'profile_file={path.with_suffix(".profile.csv")}','sig_figs=17','refresh=0'])
                    started = time.perf_counter_ns()
                    run_env = {**env,'ALKAT_BENCH_CSV':str(results/f'{label}.csv')} if engine=='alkat' and args.alkat_csv else env
                    if args.qualify:run_env={**run_env,'ALKAT_BENCH_SEED':str(17+rep)}
                    processes = run_chain_processes(commands,run_env,args.chain_workers)
                    wall = (time.perf_counter_ns()-started)/1e9
                    for i,process in enumerate(processes):
                        (results/f'{label}-{i}.stdout').write_text(process.stdout)
                        (results/f'{label}-{i}.stderr').write_text(process.stderr)
                    success = all(c.returncode==0 for c in processes)
                    row = dict(case=case,engine=engine,rep=rep,wall_seconds=wall,success=success,
                               commands=commands,returncodes=[c.returncode for c in processes])
                    try:
                        if engine == 'alkat':
                            row['metrics'] = read_metrics(processes[0].stdout.splitlines()[-1])
                            row['success'] &= row['metrics']['completed']==1000*args.chains and not row['metrics']['failures']
                        elif success:
                            row['metrics'] = parse_stan(paths,allow_missing_profile=args.qualify)
                            diag_started=time.perf_counter()
                            diag = run_process([str(alkat),model,str(sampling_data(case))],
                                env={**env,'ALKAT_BENCH_STAN_CSVS':':'.join(map(str,paths))},text=True,capture_output=True,check=False)
                            row['diagnostic_returncode']=diag.returncode
                            row['diagnostic_wall_seconds']=time.perf_counter()-diag_started
                            if args.qualify:
                                row['wall_seconds']+=row['diagnostic_wall_seconds']
                                (results/f'{label}-diagnostics.stdout').write_text(diag.stdout)
                                (results/f'{label}-diagnostics.stderr').write_text(diag.stderr)
                            if diag.returncode==0:
                                row['metrics'].update(read_metrics(diag.stdout))
                            else:
                                row['diagnostic_error'] = diag.stderr
                        row['success'] = completed_run(row, args.chains)
                    except (ValueError,KeyError,IndexError,OSError,TypeError) as error:
                        row['success'] = False
                        row['parse_error'] = repr(error)
                    row['diagnostic_pass'], row['diagnostic_reason'] = statistical_qualification(row, manifest)
                    if not row['success']:
                        row['failure_reason'] = row.get('parse_error', 'nonzero child exit or incomplete retained draws')
                    if args.qualify:
                        witness={k:row[k] for k in ('wall_seconds','returncodes','diagnostic_returncode') if k in row}
                        (results/f'{label}-process.json').write_text(json.dumps(witness)+'\n')
                        row['files']={str(p.relative_to(results)):sha(p) for p in results.glob(label+'*') if p.is_file()}
                    rows.append(row)
                    output.write(json.dumps(row)+'\n')
                    output.flush()
                    (results/'summary.json').write_text(json.dumps(summarize(rows,manifest),indent=2)+'\n')
                    if args.qualify:
                        (results/'qualification.json').write_text(json.dumps(sampling_report(results),indent=2)+'\n')
                    print(label, 'complete'  if row['success'] else 'FAILED', f'{wall:.6f}s',flush=True)


def sampling_data(case):
    return ROOT/'data'/f'{case}.json' if case=='radon' else ROOT/'data'/f'{case}.txt'


def scientific_qualification(metrics, dimension, chains, policy):
    """Extra opt-in I4.5 gates; historical admission stays unchanged."""
    quantities=metrics.get('scientific_quantities')
    required=2*dimension+(4 if dimension==5 and policy.get('case')=='covariance' else 0)
    if not isinstance(quantities,list) or len(quantities)!=required:
        return 'missing scientific quantities'
    names=[q.get('name') for q in quantities if isinstance(q,dict)]
    if len(names)!=required or any(not isinstance(n,str) or not n for n in names) or len(set(names))!=required:
        return 'invalid scientific quantity identities'
    coordinates={(q.get('coordinate'),q.get('kind')) for q in quantities if q.get('kind')!='derived'}
    if coordinates!={(j,kind) for j in range(dimension) for kind in ('mean','second_moment')}:
        return 'incomplete original-coordinate estimands'
    for q in quantities:
        if any(not finite_number(q.get(k)) for k in ('rhat','rank_rhat','folded_rhat','bulk_ess','tail_ess','mean','mcse_mean','mean_ess')):
            return 'undefined scientific diagnostics or MCSE'
        if not (0<q['rhat']<1.01 and q['bulk_ess']>=100*chains and q['tail_ess']>=100*chains
                and q['mean_ess']>0 and q['mcse_mean']>=0):
            return 'scientific mixing thresholds failed'
    energy=metrics.get('energy_diagnostics')
    if not isinstance(energy,list) or len(energy)!=chains or any(not isinstance(e,dict)
            or not finite_number(e.get('ebfmi')) or e['ebfmi']<policy['minimum_ebfmi']
            or e.get('transitions')!=1000 for e in energy):
        return 'missing or low energy mixing (comparison warning gate)'
    if type(metrics.get('retained_depth_saturations')) is not int or metrics['retained_depth_saturations']!=0:
        return 'depth saturation or unavailable depth evidence'
    if type(metrics.get('evaluations')) is not int or metrics['evaluations']<=0:
        return 'target-call count unavailable'
    return None


def scientific_pairs(rows, plan):
    """Pair complete independent-seed repetitions, including reference MC error.

    Bootstrap intervals describe repeated-run uncertainty under that design, not
    a convergence proof or a guaranteed interval for an ESS estimator.
    """
    import random
    rng=random.Random(17045)
    output=[]
    for case in plan['cases']:
        ratios=[];reasons=[];details=[]
        for rep in range(plan['reps']):
            both={r['engine']:r for r in rows if (r['case'],r['rep'])==(case,rep)}
            if not all(e in both and statistical_qualification(both[e],plan)[0] for e in ('alkat','stan')):
                reasons.append(dict(rep=rep,reason='incomplete or diagnostic-ineligible pair'));continue
            a,b=(both[e] for e in ('alkat','stan'))
            qa,qb=(r['metrics']['scientific_quantities'] for r in (a,b))
            if [(q['name'],q['kind'],q['coordinate']) for q in qa]!=[(q['name'],q['kind'],q['coordinate']) for q in qb] or not functional_agreement(qa,qb,6.):
                reasons.append(dict(rep=rep,reason='scientific mean/second-moment disagreement with combined reference MCSE'));continue
            ess=lambda r:min(q['bulk_ess'] for q in r['metrics']['scientific_quantities'])/r['wall_seconds']
            ratios.append(ess(a)/ess(b))
            details.append(dict(rep=rep,alkat_ess_per_second=ess(a),stan_ess_per_second=ess(b),
                quantities=[dict(name=x['name'],alkat_mean=x['mean'],stan_mean=y['mean'],alkat_mcse=x['mcse_mean'],stan_mcse=y['mcse_mean'],combined_mcse=math.hypot(x['mcse_mean'],y['mcse_mean'])) for x,y in zip(qa,qb,strict=True)]))
        admitted=len(ratios)==plan['reps'] and plan['reps']>=7
        interval=None
        if admitted:
            medians=sorted(statistics.median(rng.choices(ratios,k=len(ratios))) for _ in range(10000))
            interval=dict(level=.95,lower=medians[250],upper=medians[9749],method='paired repetition percentile bootstrap; seven independent seed sets; exploratory coverage')
        output.append(dict(case=case,qualified_pairs=len(ratios),planned=plan['reps'],rankable=admitted,
            withheld=reasons,alkat_over_stan_scientific_ess_per_second=describe(ratios) if admitted else None,
            interval=interval,per_repetition=details,
            scope='full process workflows including output and diagnostics; estimator-specific mixing/MCSE admission; no equivalent-adaptation claim'))
    return output


def sampling_report(directory):
    """Replay raw sampling records, never cached metrics/pass flags."""
    directory=Path(directory);plan=read_metrics((directory/'manifest.json').read_text())
    from replay import journal
    records=[];seen=set()
    for row in journal(directory/'records.jsonl'):
        key=row['case'],row['engine'],row['rep']
        if key in seen or key[0] not in plan['cases'] or key[1] not in ('alkat','stan') or type(key[2]) is not int or not 0<=key[2]<plan['reps']:
            raise ValueError('duplicate or unknown sampling identity')
        seen.add(key)
        label=f'{row["case"]}-{row["rep"]}-{row["engine"]}'
        required={f'{label}-0.stdout',f'{label}-0.stderr',f'{label}-process.json'}
        if row['engine']=='alkat':required.add(f'{label}.csv')
        else:
            required.update(f'{label}-{c}.csv' for c in range(plan['chains']))
            if row.get('diagnostic_returncode')==0:required.add(f'{label}-diagnostics.stdout')
        # Failed children can legitimately have no CSV; never rank them.
        if not {f'{label}-0.stdout',f'{label}-0.stderr',f'{label}-process.json'}.issubset(row['files']):
            raise ValueError('missing raw sampling evidence')
        for name,digest in row['files'].items():
            if Path(name).is_absolute() or '..' in Path(name).parts or sha(directory/name)!=digest:
                raise ValueError('changed or unsafe sampling output')
        witness=read_metrics((directory/f'{label}-process.json').read_text())
        row=dict(row,**witness,success=False,metrics={})
        if all(code==0 for code in row['returncodes']) and not required.issubset(row['files']):
            raise ValueError('missing raw sampling evidence')
        try:
            if any(code!=0 for code in row['returncodes']):raise ValueError('failed child')
            if row['engine']=='alkat':row['metrics']=read_metrics((directory/f'{label}-0.stdout').read_text().splitlines()[-1])
            else:
                row['metrics']=parse_stan([directory/f'{label}-{c}.csv' for c in range(plan['chains'])],allow_missing_profile=True)
                if row.get('diagnostic_returncode')!=0:raise ValueError('failed reference diagnostics')
                row['metrics'].update(read_metrics((directory/f'{label}-diagnostics.stdout').read_text()))
            row['success']=completed_run(dict(row,success=True),plan['chains'])
        except (OSError,ValueError,KeyError,IndexError,TypeError) as error:row['failure_reason']=str(error)
        records.append(row)
    return dict(summary=summarize(records,plan),pairs=scientific_pairs(records,plan),
                planned=plan['total_planned'],attempted=len(records),unstarted=plan['total_planned']-len(records))

if __name__ == '__main__':
    main()
