# SPDX-License-Identifier: Apache-2.0
"""Copy raw official capture slices; all format conversion/preprocessing runs on Android."""
import argparse
import hashlib
import json
from pathlib import Path
from safetensors import safe_open

ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=int,default=100)
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/nss-sequence-accuracy')
    args=p.parse_args();assert 2<=args.frames<=100
    manifest=json.loads((ROOT/'artifacts/nss-reference/dataset-full-resolution.json').read_text())
    source=ROOT/manifest['path'];assert sha(source)==manifest['sha256']
    out=args.output;out.mkdir(exist_ok=False)
    frames=[];last_sequence=None
    with safe_open(source,framework='np') as data,(out/'capture.bin').open('wb') as stream:
        for index in range(args.frames):
            offset=stream.tell()
            for key,shape,dtype in [('colour_linear',(1,3,540,960),'float16'),('depth',(1,1,540,960),'float32'),('motion_lr',(1,2,540,960),'float16')]:
                tensor=data.get_slice(key)[index:index+1]
                assert tensor.shape==shape and str(tensor.dtype)==dtype
                stream.write(tensor.tobytes())
            metadata={dest:data.get_slice(key)[index:index+1].reshape(-1).tolist() for key,dest in
                      [('jitter','jitter_yx'),('depth_params','depth_params'),('render_size','render_size_yx')]}
            metadata['exposure_log']=float(data.get_slice('exposure')[index,0])
            seq=int(data.get_slice('seq')[index,0])
            frames.append({'source_format':'safetensors_chw_raw','capture':'capture.bin','offset':offset,
                'metadata':metadata,'dataset_frame':index,'sequence_id':seq,'reset':seq!=last_sequence,
                'exposure_override_log':2.0,'save':index in {0,args.frames-1},'save_linear':True})
            last_sequence=seq
    sequence={'schema_version':1,'profile':'nss_v1_0_1_high_960x540','frames':frames,
              'scope':f'{args.frames} consecutive real test frames with independent per-backend recurrent history. Exposure override log=2 matches Model Gym reference config. No ground truth enters inference.'}
    (out/'sequence.json').write_text(json.dumps(sequence,indent=2)+'\n')
    report={'status':'raw_capture_ready','dataset':manifest,'frame_count':args.frames,
            'host_processing':'Unmodified CHW tensor bytes copied from verified safetensors. Android packs colour/motion, builds push constants, runs pre/inference/postprocessing.',
            'files':{n:sha(out/n) for n in ['capture.bin','sequence.json']},'recipe_sha256':sha(Path(__file__))}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(out)

if __name__=='__main__':main()
