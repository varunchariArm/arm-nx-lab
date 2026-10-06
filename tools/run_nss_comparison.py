# SPDX-License-Identifier: Apache-2.0
"""Run workload-gated NSS accuracy and fixed-input timing through executor_runner."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from run_nss_pte import sha, verify_package

ROOT=Path(__file__).resolve().parents[1]
CONFIGS=['nx_int8','cpu_fp32','cpu_int8','vulkan_fp32','vulkan_fp16']
CRITERIA={
    'scope':'Project demo gates for this one official 100-frame scene, fixed before device accuracy results; not Arm product specifications or dataset-wide qualification.',
    'border_hr_pixels':4,'temporal_warmup_frames':4,'exposure_log':2.0,
    'nx_vs_cpu_int8_mean_psnr_difference_db_max':0.1,
    'nx_vs_cpu_int8_worst_psnr_difference_db_max':0.3,
    'nx_vs_cpu_fp32_mean_psnr_loss_db_max':0.1,
    'nx_vs_cpu_fp32_worst_psnr_loss_db_max':0.3,
    'nx_vs_cpu_fp32_mean_ssim_loss_max':0.005,
    'nx_mean_psnr_gain_over_jitter_corrected_bicubic_db_min':0.0,
    'all_outputs_finite':True,
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/nss-comparison')
    p.add_argument('--configurations',nargs='+',choices=CONFIGS,default=CONFIGS)
    p.add_argument('--phases',nargs='+',choices=['accuracy','benchmark'],default=['accuracy','benchmark'])
    p.add_argument('--allow-idle-spec-pid',type=int)
    p.add_argument('--nx-bundle',type=Path,default=ROOT/'artifacts/nss-aot')
    p.add_argument('--runtime',type=Path,default=ROOT/'artifacts/nss-runtime')
    p.add_argument('--serial',default=os.environ.get("ADB_SERIAL"))
    p.add_argument('--capture-cache',help='Shared, hash-verified device capture for accuracy; caller owns its cleanup')
    args=p.parse_args()
    if not args.serial:
        p.error("Pass --serial or set ADB_SERIAL to your allocated device")
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    nx=verify_package(args.nx_bundle)
    identity={'nx_pte_sha256':nx['pte_sha256'],'nx_origin':nx.get('origin','published_vgf_packaging'),
              'runtime_manifest_sha256':sha(args.runtime/'runtime.json'),'serial':args.serial,
              'control_pte_sha256':{c:verify_package(ROOT/'artifacts/nss-controls'/c)['pte_sha256'] for c in CONFIGS if c!='nx_int8'}}
    path=out/'runs.json'
    report=json.loads(path.read_text()) if path.exists() else {'created_unix':time.time(),'criteria':CRITERIA,'runs':{}}
    assert report['criteria']==CRITERIA
    if report['runs'] and report.get('identity')!=identity:
        raise ValueError('Comparison inputs changed or lack identity; choose a new output directory')
    report['identity']=identity
    def save():path.write_text(json.dumps(report,indent=2)+'\n')
    report['status']='running';save()
    for phase in args.phases:
        for configuration in args.configurations:
            key=phase+'-'+configuration
            if report['runs'].get(key,{}).get('status')=='executed_quality_unvalidated':continue
            command=[sys.executable,str(ROOT/'tools/run_nss_pte.py'),'--sequence',str(ROOT/('artifacts/nss-sequence-accuracy' if phase=='accuracy' else 'artifacts/nss-sequence-published')),
                     '--runtime',str(args.runtime),'--serial',args.serial,'--bundle',str(args.nx_bundle if configuration=='nx_int8' else ROOT/'artifacts/nss-controls'/configuration)]
            if phase=='benchmark':command+=['--benchmark','--warmups','5','--repeats','60']
            if phase=='accuracy' and args.capture_cache:command+=['--capture-cache',args.capture_cache]
            if args.allow_idle_spec_pid:command+=['--allow-idle-spec-pid',str(args.allow_idle_spec_pid)]
            print('Starting',key,flush=True)
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd=ROOT)
            run_path=None
            with (out/(key+'.log')).open('w') as log:
                for line in process.stdout:
                    log.write(line);log.flush()
                    if line.startswith('Report:'):
                        run_path=Path(line.removeprefix('Report:').strip());print(line.strip(),flush=True)
                        report['runs'][key]={'status':'running','report':str(run_path.relative_to(ROOT))};save()
            code=process.wait()
            row=json.loads(run_path.read_text()) if run_path and run_path.exists() else {'status':'failed'}
            report['runs'][key]={'status':row['status'],'returncode':code,'report':str(run_path.relative_to(ROOT)) if run_path else None}
            print('Completed',key,row['status'],row.get('aggregate_ms',{}).get('executorch_method_ms'),flush=True)
            if code:
                report['status']='stopped_on_failure';save();return code
            save()
    report['status']='device_runs_completed' if all(report['runs'].get(p+'-'+c,{}).get('status')=='executed_quality_unvalidated'
        for p in ['accuracy','benchmark'] for c in CONFIGS) else 'requested_phases_completed'
    save();return 0

if __name__=='__main__':raise SystemExit(main())
