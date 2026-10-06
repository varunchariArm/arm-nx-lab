# SPDX-License-Identifier: Apache-2.0
"""Export NSS CPU and Vulkan controls without recalibrating the published QAT model."""
import argparse
import copy
import json
from pathlib import Path
import torch
from nss_core import ROOT, core, sha

def inspect_pte(path):
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir.schema import ScalarType
    program=deserialize_pte_binary(path.read_bytes()).program
    plan=program.execution_plan[0]
    assert len(program.execution_plan)==1 and plan.name=='forward'
    result={'delegates':[d.id for d in plan.delegates],'operators':[o.name for o in plan.operators]}
    for kind in ['inputs','outputs']:
        result[kind]=[]
        for index in getattr(plan,kind):
            t=plan.values[index].val
            assert t.scalar_type==ScalarType.FLOAT
            result[kind].append({'dtype':'float32','shape':list(t.sizes),'dim_order':list(t.dim_order)})
    assert len(result['inputs'])==1 and len(result['outputs'])==2
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/nss-controls')
    p.add_argument('--configurations',nargs='+',default=['cpu_fp32','cpu_int8','vulkan_fp32','vulkan_fp16'])
    args=p.parse_args();out=args.output;out.mkdir(exist_ok=True)
    from executorch.exir import to_edge_transform_and_lower, ExecutorchBackendConfig
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e
    torch.set_num_threads(4)
    sample=torch.zeros(1,12,544,960)
    report={'status':'exporting','executorch_version':'1.5.1','torch_version':torch.__version__,'exports':{},
            'scope':'CPU INT8 preserves published QAT weights and all quantization parameters. CPU/Vulkan float controls use the published original FP32 checkpoint. Shared Android pre/postprocessing and input quantization; different neural precision is explicit.'}
    manifest=out/'manifest.json'
    if manifest.exists():report['exports']=json.loads(manifest.read_text()).get('exports',{})
    for name in args.configurations:
        assert name in ['cpu_fp32','cpu_int8','vulkan_fp32','vulkan_fp16']
        model=convert_pt2e(core('qat')) if name=='cpu_int8' else core('original_fp32')
        folder=out/name;folder.mkdir(exist_ok=True)
        ep=torch.export.export(model,(sample,),strict=True)
        (folder/'export-code.txt').write_text(ep.module().code)
        partitioner=VulkanPartitioner({'force_fp16':name=='vulkan_fp16'}) if name.startswith('vulkan') else XnnpackPartitioner()
        edge=to_edge_transform_and_lower(ep,partitioner=[partitioner])
        (folder/'lowered-code.txt').write_text(edge.exported_program().module().code)
        program=edge.to_executorch(config=ExecutorchBackendConfig(extract_delegate_segments=False))
        (folder/'model.pte').write_bytes(program.buffer)
        contract=inspect_pte(folder/'model.pte')
        expected='VulkanBackend' if name.startswith('vulkan') else 'XnnpackBackend'
        assert contract['delegates'] and set(contract['delegates'])=={expected},contract
        # Any remaining portable operators must be reported rather than hidden.
        report['exports'][name]={'pte_sha256':sha(folder/'model.pte'),'contract':contract,
            'neural_precision':'INT8 with portable boundary operators' if name=='cpu_int8' else ('FP16' if name.endswith('fp16') else 'FP32'),
            'checkpoint':'nss_v1_0_1_high_int8.pt' if name=='cpu_int8' else 'nss_v1_0_1_high_fp32.pt',
            'all_ops_delegated':not bool(contract['operators'])}
        (folder/'manifest.json').write_text(json.dumps({'executorch_version':'1.5.1','configuration':name,
            **report['exports'][name]},indent=2)+'\n')
        manifest.write_text(json.dumps(report,indent=2)+'\n')
        print(name,json.dumps(contract),flush=True)
    report.update(status='exported_android_validation_pending',recipe_sha256=sha(__file__),core_recipe_sha256=sha(ROOT/'tools/nss_core.py'))
    manifest.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
