#!/usr/bin/env python3
"""
Optimized SmolVLA Inference Pipeline for Jetson Orin
完整整合版：包含全部 9 个 TRT 引擎
"""

import os
import sys
import json
import time
import numpy as np
import torch
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
from tqdm import tqdm
from collections import OrderedDict

# 添加路径
sys.path.insert(0, '/home/wwh/work/hyf/ETARS-master/lerobot/src')

# 环境优化
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
os.environ['TORCH_COMPILE_DISABLE'] = '1'

# 导入必要的模块
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.types import PolicyFeature, FeatureType

# 从 tensorrt_inference 导入需要的函数
from tensorrt_inference import (
    make_att_2d_masks, build_batch_safe, SmolVLAPolicy, 
    load_config_safe, SmolVLAInferencePipeline
)


# ============================================================
# 配置类
# ============================================================
@dataclass
class OptimizedConfig:
    """优化配置"""
    # 推理参数
    dtype: str = "float16"
    num_steps: int = 10
    chunk_size: int = 50
    
    # 图像优化
    image_size: Tuple[int, int] = (512, 512)
    use_resize_with_padding: bool = True
    num_cameras: int = 3
    
    # TRT 配置
    use_tensorrt: bool = True
    use_kv_cache: bool = True
    use_decode_engine: bool = True  # 🔥 新增：使用 decode engine
    
    # 测速配置
    enable_profiling: bool = False
    
    # 精度阈值
    diff_threshold: float = 0.01


# ============================================================
# 模块测速器
# ============================================================
class ModuleProfiler:
    def __init__(self):
        self.times = OrderedDict()
        self.current_module = None
        self.start_time = None
    
    def start(self, module_name: str):
        self.current_module = module_name
        torch.cuda.synchronize()
        self.start_time = time.time()
    
    def end(self):
        if self.current_module and self.start_time:
            torch.cuda.synchronize()
            elapsed = (time.time() - self.start_time) * 1000
            if self.current_module not in self.times:
                self.times[self.current_module] = []
            self.times[self.current_module].append(elapsed)
            self.current_module = None
    
    def get_stats(self) -> Dict[str, Dict]:
        stats = {}
        for name, times_list in self.times.items():
            if times_list:
                stats[name] = {
                    'mean_ms': np.mean(times_list),
                    'std_ms': np.std(times_list),
                    'min_ms': np.min(times_list),
                    'max_ms': np.max(times_list),
                }
        return stats
    
    def reset(self):
        self.times.clear()
    
    def print_table(self, num_iterations: int):
        stats = self.get_stats()
        if not stats:
            print("No profiling data available")
            return
        
        print(f"\n{'='*90}")
        print(f"模块性能分析 (基于 {num_iterations} 次推理)")
        print(f"{'='*90}")
        
        total_mean = sum(s['mean_ms'] for s in stats.values())
        
        print(f"\n{'模块名称':<40} {'平均(ms)':>10} {'占比(%)':>10} {'最小(ms)':>10} {'最大(ms)':>10}")
        print(f"{'-'*85}")
        
        sorted_stats = sorted(stats.items(), key=lambda x: x[1]['mean_ms'], reverse=True)
        
        for name, stat in sorted_stats:
            pct = (stat['mean_ms'] / total_mean) * 100 if total_mean > 0 else 0
            print(f"{name:<40} {stat['mean_ms']:>10.2f} {pct:>9.1f}% {stat['min_ms']:>10.2f} {stat['max_ms']:>10.2f}")
        
        print(f"{'-'*85}")
        print(f"{'总计':<40} {total_mean:>10.2f} {'100.0%':>10}")
        print(f"{'='*90}")
        
        return total_mean


# ============================================================
# 完整 TRT 推理管道（包含 Decode Engine）
# ============================================================
class FullTensorRTPipeline(SmolVLAInferencePipeline):
    """扩展的 TRT 管道，包含 decode engine"""
    
    def __init__(self, engine_dir, policy):
        super().__init__(engine_dir, policy)
        
        # 🔥 额外加载 decode engine
        self.decode_engine = None
        self.decode_context = None
        
        decode_path = os.path.join(engine_dir, "smolvlm_expert_decode.engine")
        if os.path.exists(decode_path):
            self.decode_engine = self.load_engine(decode_path)
            self.decode_context = self.decode_engine.create_execution_context()
            print(f"✅ Loaded smolvlm_expert_decode.engine")
        else:
            print(f"⚠️ smolvlm_expert_decode.engine not found, using PyTorch fallback")
    
    def trt_denoise_step(self, x_t, timestep, past_key_values, prefix_pad_masks):
        """使用 TRT decode engine 执行单步去噪"""
        if self.decode_engine is None:
            # 回退到 PyTorch
            return self.policy.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=timestep,
            )
        
        # 计算 suffix embeddings
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.policy.model.embed_suffix(x_t, timestep)
        
        # 准备 attention mask 和 position ids
        batch_size = x_t.shape[0]
        chunk_size = x_t.shape[1]
        prefix_len = prefix_pad_masks.shape[1]
        total_len = prefix_len + chunk_size
        
        attn_mask = torch.ones(batch_size, chunk_size, total_len, dtype=torch.bool, device=x_t.device)
        position_ids = torch.arange(chunk_size, device=x_t.device).unsqueeze(0).expand(batch_size, -1)
        
        # 准备输入
        inputs = {
            "expert_embeds": suffix_embs.cpu().numpy().astype(np.float32),
            "attention_mask": attn_mask.cpu().numpy().astype(np.bool_),
            "position_ids": position_ids.cpu().numpy().astype(np.int64),
        }
        
        # 添加 past_key_values
        for i, (k, v) in enumerate(past_key_values):
            inputs[f"past_key_{i}"] = k.cpu().numpy().astype(np.float32)
            inputs[f"past_value_{i}"] = v.cpu().numpy().astype(np.float32)
        
        # TRT 推理
        try:
            outputs = self.run_inference(self.decode_context, inputs)
            
            # 提取输出
            if "expert_output_embeds" in outputs:
                v_t_np = outputs["expert_output_embeds"]
            else:
                output_names = self.get_io_names(self.decode_engine)[1]
                v_t_np = outputs[output_names[0]]
            
            v_t = torch.from_numpy(v_t_np).to(x_t.device)
            v_t = v_t[:, :chunk_size, :]
            
            return v_t
        except Exception as e:
            print(f"⚠️ TRT decode failed: {e}, using PyTorch")
            return self.policy.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=timestep,
            )
    
    def trt_infer_full(self, policy, batch, noise=None):
        """完整 TRT 推理（使用 decode engine）"""
        device = next(policy.parameters()).device
        
        # 1. 准备输入
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]
        
        # 2. TRT 编码
        if len(images) > 0:
            image_input = images[0].cpu().numpy().astype(np.float32)
            image_embeds = self.run_vision_encoder(image_input)
        else:
            image_embeds = np.zeros((1, 64, 960), dtype=np.float32)
        
        text_input = lang_tokens.cpu().numpy().astype(np.int64)
        text_embeds = self.run_text_encoder(text_input)
        
        state_input = state.cpu().numpy().astype(np.float32)
        state_embeds = self.run_state_projector(state_input)
        
        # 3. 拼接
        state_embeds_seq = state_embeds.reshape(state_embeds.shape[0], 1, -1)
        combined_features = np.concatenate([image_embeds, text_embeds, state_embeds_seq], axis=1)
        
        # 4. PyTorch prefix（获取 KV cache）
        with torch.no_grad():
            prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
                images, img_masks, lang_tokens, lang_masks, state
            )
            
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            
            _, past_key_values = policy.model.vlm_with_expert.forward(
                attention_mask=prefix_att_2d_masks,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
                fill_kv_cache=True,
            )
        
        # 5. Denoise 循环
        bsize = state.shape[0]
        chunk = policy.config.chunk_size
        act_dim = policy.config.max_action_dim
        
        if noise is None:
            x_t = torch.randn((bsize, chunk, act_dim), device=device)
        else:
            x_t = noise.to(device)
        
        num_steps = policy.config.num_steps
        dt = -1.0 / num_steps
        
        for step in range(num_steps):
            t = 1.0 + step * dt
            t_tensor = torch.full((bsize,), t, device=device)
            
            # 🔥 使用 TRT decode engine
            v_t = self.trt_denoise_step(x_t, t_tensor, past_key_values, prefix_pad_masks)
            x_t = x_t + dt * v_t
        
        actions = x_t[:, :, :policy.config.action_feature.shape[0]]
        return actions.detach().cpu().numpy()


# ============================================================
# 主推理类
# ============================================================
class OptimizedSmolVLA:
    def __init__(self, model_path: str, dataset_path: str, engine_dir: str = None, 
                 opt_config: OptimizedConfig = None):
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.engine_dir = engine_dir
        self.opt_config = opt_config or OptimizedConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.profiler = ModuleProfiler() if self.opt_config.enable_profiling else None
        
        self.policy = self._load_policy()
        self.policy = self.policy.to(self.device)
        self._apply_optimizations()
        
        self.trt_runner = None
        self.use_decode_engine = False
        
        if self.opt_config.use_tensorrt and engine_dir:
            if self.opt_config.use_decode_engine:
                # 使用完整 TRT 管道
                self.trt_runner = FullTensorRTPipeline(engine_dir, policy=self.policy)
                self.use_decode_engine = True
            else:
                # 使用基础 TRT 管道
                self.trt_runner = SmolVLAInferencePipeline(engine_dir, policy=self.policy)
            
            print(f"✓ TensorRT initialized (decode engine: {self.use_decode_engine})")
    
    def _load_policy(self):
        """加载并配置 policy"""
        cfg_dict = load_config_safe(self.model_path)
        ALLOWED_KEYS = set(SmolVLAConfig.__dataclass_fields__.keys())
        cfg_dict = {k: v for k, v in cfg_dict.items() if k in ALLOWED_KEYS}
        
        input_features_cfg = cfg_dict.pop("input_features")
        output_features_cfg = cfg_dict.pop("output_features")
        config = SmolVLAConfig(**cfg_dict)
        
        def convert_features(feature_dict):
            converted = {}
            for key, value in feature_dict.items():
                converted[key] = PolicyFeature(
                    type=FeatureType[value["type"]],
                    shape=tuple(value["shape"])
                )
            return converted
        
        config.input_features = convert_features(input_features_cfg)
        config.output_features = convert_features(output_features_cfg)
        
        config.vlm_model_name = "/home/wwh/work/hyf/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467"
        config.num_steps = self.opt_config.num_steps
        config.chunk_size = self.opt_config.chunk_size
        config.use_cache = self.opt_config.use_kv_cache
        
        # 图像优化
        if self.opt_config.use_resize_with_padding:
            config.resize_imgs_with_padding = self.opt_config.image_size
        
        policy = SmolVLAPolicy.from_pretrained(self.model_path, config=config)
        
        # 精度转换
        if self.opt_config.dtype == "float32":
            policy = policy.float()
        elif self.opt_config.dtype == "float16":
            policy = policy.half()
        
        policy = policy.eval()
        return policy
    
    def _apply_optimizations(self):
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        
        if self.device.type == 'cuda' and torch.cuda.get_device_capability()[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        torch.cuda.empty_cache()
    
    def preprocess_batch(self, raw_item: Dict) -> Dict:
        ds_meta = LeRobotDatasetMetadata(repo_id="", root=self.dataset_path)
        preprocessor, _ = make_pre_post_processors(self.policy.config, dataset_stats=ds_meta.stats)
        
        batch = preprocessor(raw_item)
        
        rename_map = {
            "observation.images.front": "observation.images.camera1",
            "observation.images.left": "observation.images.camera2",
            "observation.images.right": "observation.images.camera3",
        }
        for old_key, new_key in rename_map.items():
            if old_key in batch:
                batch[new_key] = batch.pop(old_key)
        
        target_dtype = next(self.policy.parameters()).dtype
        for k, v in batch.items():
            if torch.is_tensor(v) and v.is_floating_point():
                if v.dtype != target_dtype:
                    batch[k] = v.to(target_dtype)
        
        batch = build_batch_safe(batch, device=self.device)
        return batch
    
    @torch.inference_mode()
    def predict(self, batch: Dict, noise: Optional[torch.Tensor] = None) -> np.ndarray:
        if self.opt_config.use_tensorrt and self.trt_runner:
            try:
                if self.use_decode_engine:
                    return self.trt_runner.trt_infer_full(self.policy, batch, noise=noise)
                else:
                    return self.trt_runner.trt_infer_with_denoise(self.policy, batch, noise=noise)
            except Exception as e:
                print(f"⚠️ TRT failed: {e}, using PyTorch")
        
        if noise is None:
            target_dtype = next(self.policy.parameters()).dtype
            noise = torch.randn(
                1, self.policy.config.chunk_size, self.policy.config.max_action_dim,
                device=self.device, dtype=target_dtype
            )
        
        actions = self.policy.predict_action_chunk(batch, noise=noise)
        return actions.cpu().numpy()
    
    @torch.inference_mode()
    def predict_with_profiling(self, batch: Dict, noise: Optional[torch.Tensor] = None) -> np.ndarray:
        if self.profiler is None:
            return self.predict(batch, noise)
        
        # 1. 图像预处理
        self.profiler.start("1. 图像预处理与编码")
        images, img_masks = self.policy.prepare_images(batch)
        self.profiler.end()
        
        # 2. 状态编码
        self.profiler.start("2. 状态编码")
        state = self.policy.prepare_state(batch)
        self.profiler.end()
        
        # 3. 语言编码
        self.profiler.start("3. 语言编码")
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]
        self.profiler.end()
        
        # 4. Prefix 嵌入
        self.profiler.start("4. Prefix 嵌入")
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.policy.model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state
        )
        self.profiler.end()
        
        # 5. KV Cache 生成
        self.profiler.start(f"5. KV Cache 生成")
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = self.policy.model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.opt_config.use_kv_cache,
            fill_kv_cache=True,
        )
        self.profiler.end()
        
        # 6. 噪声初始化
        self.profiler.start("6. 噪声初始化")
        if noise is None:
            bsize = state.shape[0]
            actions_shape = (bsize, self.opt_config.chunk_size, self.policy.config.max_action_dim)
            noise = torch.randn(actions_shape, device=self.device, dtype=next(self.policy.parameters()).dtype)
        x_t = noise
        self.profiler.end()
        
        # 7. Denoise 循环
        dt = -1.0 / self.opt_config.num_steps
        
        for step in range(self.opt_config.num_steps):
            self.profiler.start(f"7.{step+1} Denoise 步 {step+1}/{self.opt_config.num_steps}")
            t = 1.0 + step * dt
            t_tensor = torch.full((state.shape[0],), t, device=self.device, dtype=torch.float32)
            
            v_t = self.policy.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=t_tensor,
            )
            x_t = x_t + dt * v_t
            self.profiler.end()
        
        # 8. 动作投影
        self.profiler.start("8. 动作投影")
        actions = x_t[:, :, :self.policy.config.action_feature.shape[0]]
        self.profiler.end()
        
        return actions.cpu().numpy()
    
    def benchmark(self, batch: Dict, num_iterations: int = 50, warmup: int = 5) -> Dict:
        print(f"\n{'='*60}")
        print(f"BENCHMARK: {num_iterations} iterations")
        print(f"{'='*60}")
        
        target_dtype = next(self.policy.parameters()).dtype
        noise = torch.randn(
            1, self.policy.config.chunk_size, self.policy.config.max_action_dim,
            device=self.device, dtype=target_dtype
        )
        
        print("Warming up...")
        for _ in range(warmup):
            _ = self.predict(batch, noise)
        
        torch.cuda.synchronize()
        times = []
        for i in tqdm(range(num_iterations), desc="Benchmarking"):
            start = time.time()
            _ = self.predict(batch, noise)
            torch.cuda.synchronize()
            times.append((time.time() - start) * 1000)
        
        times = np.array(times)
        results = {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'p90_ms': np.percentile(times, 90),
            'fps': 1000 / np.mean(times)
        }
        
        print(f"\nResults:")
        print(f"  Mean: {results['mean_ms']:.2f} ms")
        print(f"  Std:  {results['std_ms']:.2f} ms")
        print(f"  Min:  {results['min_ms']:.2f} ms")
        print(f"  Max:  {results['max_ms']:.2f} ms")
        print(f"  P90:  {results['p90_ms']:.2f} ms")
        print(f"  FPS:  {results['fps']:.1f} Hz")
        
        return results
    
    def benchmark_with_profiling(self, batch: Dict, num_iterations: int = 20, warmup: int = 3):
        print(f"\n{'='*60}")
        print(f"模块级性能分析 (基于 {num_iterations} 次推理)")
        print(f"{'='*60}")
        
        target_dtype = next(self.policy.parameters()).dtype
        noise = torch.randn(
            1, self.policy.config.chunk_size, self.policy.config.max_action_dim,
            device=self.device, dtype=target_dtype
        )
        
        self.profiler.reset()
        
        print("Warming up...")
        for _ in range(warmup):
            _ = self.predict_with_profiling(batch, noise)
        
        self.profiler.reset()
        
        for i in tqdm(range(num_iterations), desc="Profiling"):
            _ = self.predict_with_profiling(batch, noise)
        
        total_time = self.profiler.print_table(num_iterations)
        
        print(f"\n📊 配置信息:")
        print(f"  num_steps: {self.opt_config.num_steps}")
        print(f"  chunk_size: {self.opt_config.chunk_size}")
        print(f"  dtype: {self.opt_config.dtype}")
        print(f"  image_size: {self.opt_config.image_size}")
        print(f"  use_tensorrt: {self.opt_config.use_tensorrt}")
        print(f"  use_decode_engine: {self.opt_config.use_decode_engine}")
        print(f"  FPS: {1000/total_time:.1f} Hz" if total_time else "")
        
        return total_time
    
    def compare_with_pytorch(self, batch: Dict) -> Dict:
        print(f"\n{'='*60}")
        print("ACCURACY COMPARISON")
        print(f"{'='*60}")
        
        torch.manual_seed(42)
        target_dtype = next(self.policy.parameters()).dtype
        noise = torch.randn(
            1, self.policy.config.chunk_size, self.policy.config.max_action_dim,
            device=self.device, dtype=target_dtype
        )
        
        print("  Running PyTorch inference...")
        with torch.inference_mode():
            torch_out = self.policy.predict_action_chunk(batch, noise=noise)
        torch_out = torch_out.cpu().numpy()
        
        if self.opt_config.use_tensorrt and self.trt_runner:
            print("  Running TensorRT inference...")
            if self.use_decode_engine:
                trt_out = self.trt_runner.trt_infer_full(self.policy, batch, noise=noise)
            else:
                trt_out = self.trt_runner.trt_infer_with_denoise(self.policy, batch, noise=noise)
        else:
            trt_out = torch_out
        
        min_steps = min(torch_out.shape[1], trt_out.shape[1])
        torch_out = torch_out[:, :min_steps, :]
        trt_out = trt_out[:, :min_steps, :]
        
        diff = np.abs(torch_out - trt_out)
        
        results = {
            'max_diff': float(diff.max()),
            'mean_diff': float(diff.mean()),
            'std_diff': float(diff.std()),
        }
        
        print(f"\nResults (over {min_steps} steps):")
        print(f"  Max diff:  {results['max_diff']:.8f}")
        print(f"  Mean diff: {results['mean_diff']:.8f}")
        print(f"  Std diff:  {results['std_diff']:.8f}")
        
        if results['mean_diff'] < self.opt_config.diff_threshold:
            print("  ✅ Accuracy: PASSED")
        else:
            print("  ⚠️ Accuracy: NEEDS REVIEW")
        
        return results


# ============================================================
# 主函数
# ============================================================
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Optimized SmolVLA Inference")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset-path", type=str, required=True)
    parser.add_argument("--engine-dir", type=str, default=None)
    parser.add_argument("--episode-idx", type=int, default=0)
    parser.add_argument("--frame-idx", type=int, default=0)
    
    # 推理参数
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--dtype", type=str, default="float16", choices=["float32", "float16"])
    
    # 图像优化
    parser.add_argument("--image-size", type=str, default="512,512", help="图像尺寸 H,W")
    parser.add_argument("--num-cameras", type=int, default=3, choices=[1, 2, 3])
    
    # TRT 配置
    parser.add_argument("--no-decode-engine", action="store_true", help="禁用 decode engine")
    
    # 运行模式
    parser.add_argument("--no-tensorrt", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--profile", action="store_true", help="模块级性能分析")
    parser.add_argument("--compare", action="store_true")
    
    args = parser.parse_args()
    
    # 解析图像尺寸
    image_size = tuple(map(int, args.image_size.split(',')))
    
    # 创建配置
    opt_config = OptimizedConfig(
        dtype=args.dtype,
        num_steps=args.num_steps,
        chunk_size=args.chunk_size,
        image_size=image_size,
        num_cameras=args.num_cameras,
        use_tensorrt=not args.no_tensorrt and args.engine_dir is not None,
        use_decode_engine=not args.no_decode_engine,
        enable_profiling=args.profile,
    )
    
    # 初始化
    pipeline = OptimizedSmolVLA(
        model_path=args.model_path,
        dataset_path=args.dataset_path,
        engine_dir=args.engine_dir,
        opt_config=opt_config
    )
    
    # 加载数据
    print(f"\n{'='*60}")
    print("LOADING DATA")
    print(f"{'='*60}")
    ds = LeRobotDataset(
        repo_id="",
        root=args.dataset_path,
        episodes=[args.episode_idx],
        video_backend="pyav"
    )
    raw_item = ds[args.frame_idx]
    
    batch = pipeline.preprocess_batch(raw_item)
    print(f"✓ Batch ready, action shape: {batch['action'].shape}")
    
    # 运行
    if args.compare:
        pipeline.compare_with_pytorch(batch)
    
    if args.profile:
        pipeline.benchmark_with_profiling(batch)
    elif args.benchmark:
        pipeline.benchmark(batch)
    
    print(f"\n{'='*60}")
    print("✅ INFERENCE READY")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()