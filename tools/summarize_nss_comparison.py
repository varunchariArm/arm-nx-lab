# SPDX-License-Identifier: Apache-2.0
"""Qualify captured NSS outputs against aligned HDR ground truth, then compare timings."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from safetensors import safe_open
import torch
import torch.nn.functional as F
from run_nss_comparison import ROOT, CONFIGS, CRITERIA


def decode(path):
    packed=np.fromfile(path,dtype='<u4').reshape(1080,1920)
    result=[]
    for shift,m in [(0,6),(11,6),(22,5)]:
        bits=(packed>>shift)&((1<<(m+5))-1);e=(bits>>m).astype(np.int32);f=bits&((1<<m)-1)
        if np.any(e==31):raise ValueError('Non-finite reconstructed HDR pixels')
        result.append(np.where(e==0,np.ldexp(f.astype(np.float32),-14-m),np.ldexp(1+f.astype(np.float32)/(1<<m),e-15)))
    return np.stack(result,axis=-1)

def tonemap(x):
    x=np.maximum(x,0)*np.float32(np.exp(2));return x/(1+x)

def metrics(a,b):
    assert np.isfinite(a).all() and np.isfinite(b).all(), 'Non-finite accuracy input'
    a=a[4:-4,4:-4];b=b[4:-4,4:-4]
    d=a.astype(np.float64)-b
    mse=float(np.mean(d*d))
    luminance=lambda t:t[...,0]*np.float32(.2126)+t[...,1]*np.float32(.7152)+t[...,2]*np.float32(.0722)
    x=luminance(a);y=luminance(b)
    filt=lambda t:gaussian_filter(t,sigma=1.5,radius=5,mode='reflect')
    mx,my=filt(x),filt(y);vx=filt(x*x)-mx*mx;vy=filt(y*y)-my*my;cov=filt(x*y)-mx*my
    s=((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
    return {'psnr_rgb_db':float(-10*np.log10(mse)) if mse else 999.,'ssim_y':float(s[5:-5,5:-5].mean()),
            'mae_rgb':float(np.mean(abs(d))),'max_abs_rgb':float(abs(d).max())}

def png(path,a):
    a=np.clip(a,0,1)
    gamma=np.where(a<=.0031308,12.92*a,1.055*np.power(a,1/2.4)-.055)
    Image.fromarray(np.rint(gamma*255).astype(np.uint8)).save(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=ROOT/'artifacts/nss-comparison')
    p.add_argument('--available-only',action='store_true')
    p.add_argument('--reuse-quality',action='store_true',help='Refresh timing/report output using unchanged, fully evaluated accuracy runs')
    args=p.parse_args();out=args.directory;runs=json.loads((out/'runs.json').read_text())
    assert runs['criteria']==CRITERIA
    configs=[c for c in CONFIGS if runs['runs'].get('accuracy-'+c,{}).get('status')=='executed_quality_unvalidated']
    if not args.available_only:assert configs==CONFIGS
    reports={c:json.loads((ROOT/runs['runs']['accuracy-'+c]['report']).read_text()) for c in configs}
    folders={c:(ROOT/runs['runs']['accuracy-'+c]['report']).parent/'frames' for c in configs}
    for r in reports.values():
        assert r['device_cleanup']=='verified' and len(r['pipeline']['frames'])==100
        assert r['sequence_manifest']['files']==reports[configs[0]]['sequence_manifest']['files']
    dataset=json.loads((ROOT/'artifacts/nss-reference/dataset-full-resolution.json').read_text())
    seq=ROOT/dataset['path']
    fingerprints={c:hashlib.sha256((ROOT/runs['runs']['accuracy-'+c]['report']).read_bytes()).hexdigest() for c in configs}
    cached=None
    if args.reuse_quality:
        cached=json.loads((out/'summary.json').read_text())
        assert cached['configurations']==configs==CONFIGS and cached['status']=='evaluated'
        assert cached['recipe_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        assert cached['accuracy_report_sha256']==fingerprints and cached['dataset']==dataset
    torch.set_num_threads(4)
    report={'status':'evaluating','criteria':CRITERIA,'dataset':dataset,'configurations':configs,'frames':[],
        'metrics_scope':'Scene-linear packed device output decoded for offline evaluation only. Exposure exp(2), Reinhard float RGB PSNR; 4 HR pixel border. SSIM uses Rec.709 luminance, Gaussian 11x11 sigma 1.5 and valid interior. First 4 frames excluded from steady quality aggregates. One official scene only.',
        'baseline':'Bicubic sampling of scene-linear capture, corrected for captured jitter with border clamping, then identical exposure and Reinhard tone mapping.',
        'temporal_scope':'Flow-warped change in reconstruction residual versus ground truth, using captured HR motion, valid on-screen pixels, no disocclusion mask; diagnostic rather than an official temporal quality metric.',
        'quality':{},'benchmark':{},'accuracy_report_sha256':fingerprints,'quality_reused':bool(cached),
        'model_provenance':{c:{'pte_sha256':r['model']['pte_sha256'],
            'origin':r['model'].get('origin','published_vgf_packaging' if c=='nx_int8' else 'checkpoint_export'),
            'input_contract':r['model']['contract']['inputs']} for c,r in reports.items()}}
    rows=report['frames'];previous_errors={}
    if cached:rows.extend(cached['frames'])
    yy,xx=torch.meshgrid(torch.arange(1080,dtype=torch.float32),torch.arange(1920,dtype=torch.float32),indexing='ij')
    with safe_open(seq,framework='np') as data:
        for i in range(0 if cached else 100):
            truth=tonemap(data.get_slice('ground_truth_linear')[i].astype(np.float32).transpose(1,2,0))
            lr=data.get_slice('colour_linear')[i].astype(np.float32)
            jitter=data.get_slice('jitter')[i].reshape(2)
            grid=torch.stack(((xx+.5)/1920*2-1-float(jitter[1])*2/960,
                              (yy+.5)/1080*2-1-float(jitter[0])*2/540),dim=-1).unsqueeze(0)
            bic=F.grid_sample(torch.from_numpy(lr).unsqueeze(0),grid,mode='bicubic',padding_mode='border',align_corners=False)[0].permute(1,2,0).numpy()
            predicted={c:tonemap(decode(folders[c]/f'frame-{i:03d}-linear-r11g11b10.bin')) for c in configs}
            predicted['bicubic']=tonemap(bic)
            row={'frame':i,'quality':{c:metrics(a,truth) for c,a in predicted.items()}}
            if i:
                motion=data.get_slice('motion')[i].astype(np.float32)
                gx=xx-torch.from_numpy(motion[1]);gy=yy-torch.from_numpy(motion[0])
                valid=((gx>=4)&(gx<1916)&(gy>=4)&(gy<1076)).numpy();valid[:4]=False;valid[-4:]=False;valid[:,:4]=False;valid[:,-4:]=False
                warp_grid=torch.stack(((gx+.5)/1920*2-1,(gy+.5)/1080*2-1),dim=-1).unsqueeze(0)
            for c,a in predicted.items():
                error=a-truth
                if i:
                    previous=torch.from_numpy(previous_errors[c].transpose(2,0,1).copy()).unsqueeze(0)
                    warped=F.grid_sample(previous,warp_grid,mode='bilinear',padding_mode='border',align_corners=False)[0].permute(1,2,0).numpy()
                    row['quality'][c]['temporal_residual_rmse']=float(np.sqrt(np.mean((error[valid]-warped[valid])**2,dtype=np.float64)))
                previous_errors[c]=error
            if 'nx_int8' in predicted and 'cpu_int8' in predicted:
                row['nx_vs_cpu_int8']=metrics(predicted['nx_int8'],predicted['cpu_int8'])
            if 'cpu_fp32' in predicted:
                row['vs_cpu_fp32']={c:metrics(a,predicted['cpu_fp32']) for c,a in predicted.items() if c!='cpu_fp32'}
            rows.append(row)
            if i in {0,49,99}:
                png(out/f'frame-{i:03d}-truth.png',truth)
                for c,a in predicted.items():png(out/f'frame-{i:03d}-{c}.png',a)
            if i%10==0:print('Evaluated',i, {c:round(v['psnr_rgb_db'],3) for c,v in row['quality'].items()},flush=True)
    for c in [*configs,'bicubic']:
        report['quality'][c]={key:float(np.mean([r['quality'][c][key] for r in rows[4:]]))
                              for key in rows[4]['quality'][c]}
    checks={}
    if all(c in configs for c in ['nx_int8','cpu_int8','cpu_fp32']):
        nx=np.array([r['quality']['nx_int8']['psnr_rgb_db'] for r in rows[4:]])
        cpu=np.array([r['quality']['cpu_int8']['psnr_rgb_db'] for r in rows[4:]])
        fp=np.array([r['quality']['cpu_fp32']['psnr_rgb_db'] for r in rows[4:]])
        values={'nx_vs_cpu_int8_mean_psnr_difference_db_max':float(abs(nx-cpu).mean()),
                'nx_vs_cpu_int8_worst_psnr_difference_db_max':float(abs(nx-cpu).max()),
                'nx_vs_cpu_fp32_mean_psnr_loss_db_max':float((fp-nx).mean()),
                'nx_vs_cpu_fp32_worst_psnr_loss_db_max':float((fp-nx).max()),
                'nx_vs_cpu_fp32_mean_ssim_loss_max':report['quality']['cpu_fp32']['ssim_y']-report['quality']['nx_int8']['ssim_y'],
                'nx_mean_psnr_gain_over_jitter_corrected_bicubic_db_min':report['quality']['nx_int8']['psnr_rgb_db']-report['quality']['bicubic']['psnr_rgb_db']}
        checks={k:{'value':v,'threshold':CRITERIA[k],'passed':v>=CRITERIA[k] if k.endswith('_min') else v<=CRITERIA[k]} for k,v in values.items()}
    complete = configs == CONFIGS
    checks['all_outputs_finite']={'value':True,'threshold':True,'passed':True}
    report['checks']=checks
    report['accuracy_gate_passed']=all(x['passed'] for x in checks.values()) if complete else None
    report['pairwise']={}
    if 'cpu_fp32' in configs:
        report['pairwise']['vs_cpu_fp32']={c:{k:float(np.mean([r['vs_cpu_fp32'][c][k] for r in rows[4:]]))
            for k in rows[4]['vs_cpu_fp32'][c]} for c in rows[4]['vs_cpu_fp32']}
    if 'cpu_int8' in configs and 'nx_int8' in configs:
        report['pairwise']['nx_vs_cpu_int8']={k:float(np.mean([r['nx_vs_cpu_int8'][k] for r in rows[4:]]))
            for k in rows[4]['nx_vs_cpu_int8']}
    report['independent_host_reference']={}
    for name,folder,key in [('fp32','host-fp32-full-resolution','nss_fp32_psnr_rgb_db'),
                            ('qat','host-qat-full-resolution','nss_qat_psnr_rgb_db')]:
        reference_path=ROOT/'artifacts/nss-reference'/folder/'report.json'
        if reference_path.exists():
            ref=json.loads(reference_path.read_text())
            assert ref['dataset']['sha256']==dataset['sha256'] and len(ref['frames'])==100
            report['independent_host_reference'][name]={
                'report':str(reference_path.relative_to(ROOT)),
                'mean_psnr_rgb_db':float(np.mean([r[key] for r in ref['frames'][4:]])),
                'scope':'Independent Model Gym pre/postprocessing, float history; QAT uses frozen Q/DQ with FP32 convolution. Reference quality only, not Android timing.'}
    for c in CONFIGS:
        item=runs['runs'].get('benchmark-'+c)
        if item and item['status']=='executed_quality_unvalidated':
            b=json.loads((ROOT/item['report']).read_text());assert b['device_cleanup']=='verified'
            report['benchmark'][c]=b['aggregate_ms']
    if 'nx_int8' in report['benchmark']:
        report['nx_speedup']={c:{key:report['benchmark'][c][key]['p50']/report['benchmark']['nx_int8'][key]['p50'] for key in ['executorch_method_ms','processing_ms']} for c in report['benchmark'] if c!='nx_int8'}
    if configs:
        source_config='nx_int8' if 'nx_int8' in configs else configs[0]
        source=folders[source_config]/'frame-099-input.png'
        expected=next(x['sha256'] for x in reports[source_config]['outputs'] if x['path']=='frames/frame-099-input.png')
        assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
        shutil.copyfile(source,out/'frame-099-input.png')
        report['gallery_input']={'source':str(source.relative_to(ROOT)),'sha256':expected,'scope':'960x540 input PNG generated by Android from the captured rendering inputs; enlarged by the browser for comparison.'}
    report['status']='evaluated' if complete else 'partial_evaluation';report['recipe_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['quality','checks','accuracy_gate_passed','nx_speedup'] if k in report},indent=2))
    labels={'input':'Original input (960×540)','truth':'Ground truth (1920×1080)',
            'nx_int8':'NX / VGF INT8','cpu_fp32':'CPU / XNNPACK FP32','cpu_int8':'CPU / XNNPACK INT8',
            'vulkan_fp32':'GPU / Vulkan FP32','vulkan_fp16':'GPU / Vulkan FP16','bicubic':'Jitter-corrected bicubic'}
    lines=['**NSS v1.0.1 High: Android backend comparison**','',
        'ExecuTorch 1.5.1 `executor_runner`, 960×540 → 1920×1080. All application pre/postprocessing runs on Android. Quality uses 100 consecutive official captured frames, with history reset only on the first frame; aggregates exclude four startup frames.', '',
        '| Configuration | PSNR RGB dB ↑ | SSIM-Y ↑ | ET method p50 / p95 ms ↓ | Processing p50 / p95 ms ↓ |',
        '| --- | ---: | ---: | ---: | ---: |']
    for c in [*configs,'bicubic']:
        q=report['quality'][c];b=report['benchmark'].get(c,{})
        timing=lambda k:f"{b[k]['p50']:.2f} / {b[k]['p95']:.2f}" if k in b else '—'
        lines.append(f"| {labels[c]} | {q['psnr_rgb_db']:.3f} | {q['ssim_y']:.5f} | {timing('executorch_method_ms')} | {timing('processing_ms')} |")
    lines+=['',f"Fixed project CPU/NX accuracy gates, plus finite-output checks for all backends: **{'PASS' if report['accuracy_gate_passed'] else 'FAIL' if complete else 'PENDING'}**. These are demo gates for this scene, not Arm specifications or dataset-wide qualification.",'',
            '| Check | Observed | Threshold | Pass |','| --- | ---: | ---: | --- |']
    for key,value in checks.items():
        fmt=lambda x:str(x) if isinstance(x,bool) else f'{x:.6f}'
        lines.append(f"| {key} | {fmt(value['value'])} | {fmt(value['threshold'])} | {value['passed']} |")
    lines+=['', '**Comparison scope**','',
        '- CPU INT8 and NX use the published QAT weights and quantization parameters. CPU FP32 and Vulkan use the original FP32 checkpoint; Vulkan FP16 changes neural arithmetic precision.',
        '- CPU exports have four XNNPACK partitions and three portable nearest-neighbor resize operations. Vulkan exports contain one Vulkan partition and no portable operators.',
        '- All variants share INT8 shader inputs and parameter outputs. CPU/Vulkan float NCHW interfaces require conversion; NX uses INT8 physical NHWC storage. Shader-boundary payload is 9,530,880 bytes/frame; the float PTE interface is 38,123,520 bytes/frame. These are application implementations with different interfaces, not a precision-identical hardware benchmark.',
        '- ET method time includes delegate transfers and any portable operators. Processing also includes Android pre/post shaders, adapter conversions, uploads/readbacks and captured-history reseeding. File loading, initial setup and diagnostic image saving are outside processing.',
        '- Timing replays the separate published captured frame: one first call plus five warmups discarded, then 60 samples, four configured CPU threads, tracing/logging disabled. One sequential batch per backend, unlocked frequencies; no sustained or energy claim.',
        '- Offline quality decodes Android scene-linear output and applies exposure exp(2), Reinhard tone mapping, a four-pixel HR border, and Gaussian 11×11 SSIM on Rec.709 luma. Bicubic is jitter-corrected; its quality is a spatial baseline, with no measured Android timing.',
        '- Execution runs verify cleanup and check competing workloads before staging/execution and afterward. Any explicitly authorized idle-SPEC exception is recorded in each run; no workload is stopped.',
        '- NX model origin: ' + report['model_provenance'].get('nx_int8',{}).get('origin','unavailable') + '. Model hashes and interfaces are recorded in summary.json.', '',
        '**Independent reference remains a separate check**','']
    for c,r in report['independent_host_reference'].items():
        lines.append(f"- Model Gym {c.upper()} reference: {r['mean_psnr_rgb_db']:.3f} dB; independent float processing/history, same frames and quality metric.")
    if all(x in report['independent_host_reference'] for x in ['fp32','qat']):
        gap=report['independent_host_reference']['fp32']['mean_psnr_rgb_db']-report['independent_host_reference']['qat']['mean_psnr_rgb_db']
        lines+=['',f'The host QAT reference loses {gap:.3f} dB versus host FP32. A larger shared Android/reference gap therefore requires processing-parity investigation; passing backend-comparison gates does not establish full Model Gym parity. Host QAT uses frozen Q/DQ with FP32 convolution and is not an INT8 CPU timing measurement.']
    lines+=['','[Images](index.html) · [All frame metrics and timings](summary.json) · [Run provenance](runs.json)','']
    (out/'report.md').write_text('\n'.join(lines))
    cards=''.join(f'<figure><img src="frame-099-{c}.png"><figcaption>{html.escape(labels[c])}</figcaption></figure>' for c in ['input','truth','bicubic',*configs])
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>NSS backend accuracy</title><style>body{font:16px system-ui;background:#f4f5f7;margin:32px}main{display:grid;grid-template-columns:repeat(2,1fr);gap:20px}figure{margin:0}img{width:100%}figcaption{padding:8px;font-weight:600}@media(max-width:800px){main{grid-template-columns:1fr}}</style><h1>NSS: identical capture across backends</h1><p>Final frame of the official 100-frame test sequence. Shared Android processing. Display images use exposure, Reinhard and sRGB; quantitative metrics use float Reinhard values.</p><p>CPU INT8 and NX use published QAT weights; float CPU/Vulkan controls use original FP32 weights. All share INT8 shader boundaries. <a href="report.md">Results and limitations</a>.</p><main>'+cards+'</main>')

if __name__=='__main__':main()
