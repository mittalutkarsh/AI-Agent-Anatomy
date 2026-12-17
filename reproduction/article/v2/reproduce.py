"""Standalone verifier. It never imports the publishing engine or calls a provider."""
from pathlib import Path
import sys,os,json,subprocess,hashlib,shutil,tempfile,unittest,socket,importlib.util
ROOT=Path(__file__).resolve().parents[2]
os.environ['TIKTOKEN_CACHE_DIR']=str(ROOT/'tokenizer-cache')
sys.path[:0]=[str(ROOT/'article/v2'),str(ROOT/'experiments')]
sys.dont_write_bytecode=True

def normalize(value):
    if isinstance(value,dict):return {k:normalize(v) for k,v in value.items() if k not in {'ms_per_token_synthetic','trace_sha256_prefix'}}
    if isinstance(value,list):return [normalize(v) for v in value]
    return value

def main():
    assert importlib.util.find_spec('engine') is None,'Publishing engine must be absent'
    # Permit the explicitly local wire test, block all external connections.
    connect=socket.socket.connect
    def local_only(self,address):
        if not isinstance(address,tuple) or address[0] not in {'127.0.0.1','::1'}:raise RuntimeError('external network disabled')
        return connect(self,address)
    socket.socket.connect=local_only
    output=ROOT/'reproduced';output.mkdir(exist_ok=True)
    tests=unittest.defaultTestLoader.discover(str(ROOT/'article/v2/tests'))
    with (output/'regressions.log').open('w') as stream:result=unittest.TextTestRunner(stream=stream,verbosity=2).run(tests)
    assert result.wasSuccessful(),(output/'regressions.log').read_text()
    from studies import context_rows,retrieval_rows,reliability_rows,summaries
    rows=list(context_rows())+list(retrieval_rows())+list(reliability_rows())
    raw=''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows)
    (output/'raw.jsonl').write_text(raw)
    summary=summaries(rows);(output/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    expected=ROOT/'article/v2/results'
    assert raw==(expected/'raw.jsonl').read_text(),'Raw controlled results differ'
    assert summary==json.loads((expected/'summary.json').read_text())
    from wire import capture
    wire=capture();assert wire==json.loads((expected/'wire.json').read_text()),'Wire exchange differs'
    (output/'wire.json').write_text(json.dumps(wire,indent=2)+'\n')
    from full_system import capture as capture_full_system
    full=capture_full_system(ROOT/'experiments/fixtures/incident_alpha')
    assert full==json.loads((expected/'full-system.json').read_text()),'Cumulative execution differs'
    (output/'full-system.json').write_text(json.dumps(full,indent=2)+'\n')
    examples=[]
    for i in range(1,10):
        path=ROOT/f'article/examples/e{i:02}.py'
        offline="import runpy,socket,sys; socket.socket.connect=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('network disabled in example')); sys.path.insert(0,sys.argv[1]); runpy.run_path(sys.argv[2],run_name='__main__')"
        p=subprocess.run([sys.executable,'-B','-c',offline,str(path.parent),str(path)],cwd=ROOT,capture_output=True,text=True,check=True)
        row=json.loads(p.stdout);assert row==json.loads((expected/'examples.json').read_text())['examples'][i-1]['result']
        examples.append(row)
    # Import and execute a complete copied legacy experiment tree in temporary storage.
    # Import-time paths, fixture generation, reports and timestamped traces stay there.
    with tempfile.TemporaryDirectory(prefix='anatomy-original-demos-') as temp:
        directory=Path(temp)/'experiments';shutil.copytree(ROOT/'experiments',directory)
        spec=importlib.util.spec_from_file_location('legacy_demo_suite',directory/'run_all.py')
        suite=importlib.util.module_from_spec(spec);sys.path.insert(0,str(directory));spec.loader.exec_module(suite)
        # incident_agent modules may already be loaded by the terminal-path regression;
        # every runner path is explicitly redirected regardless of import caching.
        suite.ROOT=directory;suite.OUT=directory/'out';suite.OUT.mkdir(exist_ok=True)
        suite.RESULTS=directory/'results';suite.FIXTURES=directory/'fixtures/incident_alpha'
        legacy=[getattr(suite,f'e{i:02}')() for i in range(1,10)]
        baseline=json.loads((ROOT/'experiments/results/report.json').read_text())['experiments']
        assert normalize(legacy)==normalize(baseline),'Legacy invariant outputs differ'
        assert all(r['pass'] for r in legacy)
    report=dict(ok=True,python=sys.version,engine_available=False,regression_tests=result.testsRun,controlled_executions=len(rows),
        controlled_raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),expected_raw_equal=True,expected_summary_equal=True,
        loopback_wire_equal=True,cumulative_execution_equal=True,examples=len(examples),preserved_demonstrations=len(legacy),external_connections_blocked=True,
        excluded_legacy_fields=['ms_per_token_synthetic (wall-clock microbenchmark)','trace_sha256_prefix (timestamped events)'])
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
