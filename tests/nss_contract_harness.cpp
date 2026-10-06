// SPDX-License-Identifier: Apache-2.0
#include "../native/runtime/nss/contracts.h"
#include "../native/third_party/stb/stb_image_write.h"
#include <iostream>
using namespace nx_nss;
template<class F> void rejects(F f) {
  bool caught=false; try {f();} catch(const std::exception&) {caught=true;}
  require(caught,"Invalid input was accepted");
}
int main(int argc,char** argv) {
  try {
    require(argc==3,"Usage: harness sequence.json output-directory");
    auto config=Json::parse(read(argv[1]));
    const auto root=std::filesystem::path(argv[1]).parent_path();
    if(config.at("frames")[0].value("source_format",std::string())=="safetensors_chw_raw") {
      const auto output=std::filesystem::path(argv[2]);
      for(size_t index=0;index<2;++index) {
        auto f=load_frame(root,config.at("frames")[index]);
        for(auto item:{std::pair<const char*,Bytes*>{"colour",&f.colour},{"motion",&f.motion},{"pre",&f.pre_push},{"post",&f.post_push}})
          write(output/(std::to_string(index)+"-"+item.first+".bin"),item.second->data(),item.second->size());
      }
      auto bad=config.at("frames")[0];bad["offset"]=uint64_t(-1);rejects([&]{load_frame(root,bad);});
      bad=config.at("frames")[0];bad["metadata"]["render_size_yx"]={100,200};rejects([&]{load_frame(root,bad);});
      require(half_to_ufloat(0x3c00,6)==(15u<<6) && half_to_ufloat(8,6)==0 && half_to_ufloat(24,6)==2,
              "FP16 to packed-float rounding failed");
      rejects([&]{half_to_ufloat(0x7c00,6);});rejects([&]{half_to_ufloat(0xbc00,6);});
      std::cout<<"Raw capture contract tests passed\n";return 0;
    }
    for(const auto& record:config.at("frames")) {
      auto f=load_frame(root,record);
      require(f.colour.size()==W*H*4 && f.seed_colour.size()==OW*OH*4,"Captured frame size mismatch");
      const float exposure=load<float>(f.pre_push,128);
      auto rgb=display_rgb(f.colour,exposure);
      require(stbi_write_png((std::filesystem::path(argv[2])/"published-input.png").c_str(),W,H,3,rgb.data(),W*3),"PNG failed");
      auto raw=f.colour; raw.resize(1); rejects([&]{display_rgb(raw,exposure);});
      rejects([&]{asset(root,"../outside");});
      rejects([&]{dds(asset(root,record["depth"]),W,H,26,4);});
      rejects([&]{push_npy(asset(root,record["pre_push"]),120);});
      HistoryState state;
      auto uninitialized=f; uninitialized.seed=false; uninitialized.reset=false;
      rejects([&]{state.prepare(uninitialized);});
      state.prepare(f); require(load<float>(f.post_push,96)==1,"Captured seed must enable history");
      state.commit(f);
      auto next=f; next.seed=false;
      store<float>(next.pre_push,32,123.f); store<float>(next.pre_push,36,456.f);
      state.prepare(next);
      require(load<float>(next.pre_push,32)==load<float>(f.pre_push,16) &&
              load<float>(next.pre_push,36)==load<float>(f.pre_push,20),"Previous jitter must follow actual preceding frame");
      next.reset=true; state.prepare(next);
      require(load<float>(next.post_push,96)==0 &&
              std::all_of(next.motion.begin(),next.motion.end(),[](uint8_t b){return b==0;}) &&
              load<float>(next.pre_push,32)==0 && load<float>(next.pre_push,36)==0,
              "Scene reset must clear history gate, previous jitter and motion");
      next.seed=true; rejects([&]{state.prepare(next);});
    }
    for(unsigned m:{5u,6u}) {
      require(unpack_ufloat(0,m)==0 && unpack_ufloat(15u<<m,m)==1 &&
              unpack_ufloat(16u<<m,m)==2 && unpack_ufloat(1,m)==std::ldexp(1.f,-14-int(m)),
              "Packed HDR decoding failed normal/subnormal/zero fixtures");
      rejects([&]{unpack_ufloat(31u<<m,m);});
    }
    Bytes white(4); store<uint32_t>(white,0,(15u<<6)|((15u<<6)<<11)|((15u<<5)<<22));
    require(display_rgb(white,1)==Bytes({188,188,188}),"Reinhard+sRGB fixture mismatch");
    std::cout << "{\"status\":\"host_contract_tests_pass\",\"device_execution\":false,\"gpu_numerical_validation\":false}\n";
    return 0;
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
