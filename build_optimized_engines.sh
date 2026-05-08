#!/bin/bash
# 优化版 TRT 引擎构建脚本

set -e

ONNX_DIR="./onnx_output"
ENGINE_DIR="./trt_engines_optimized"
PRECISION="fp16"  # fp16 或 fp32

mkdir -p "$ENGINE_DIR"

echo "=========================================="
echo "Building Optimized TensorRT Engines"
echo "=========================================="
echo "Precision: $PRECISION"
echo "ONNX dir: $ONNX_DIR"
echo "Engine dir: $ENGINE_DIR"
echo ""

# 设置精度标志
if [ "$PRECISION" == "fp16" ]; then
    PRECISION_FLAGS="--fp16"
    echo "✓ FP16 mode enabled"
else
    PRECISION_FLAGS=""
    echo "✓ FP32 mode"
fi

# 1. Text Encoder - 动态序列长度
echo ""
echo "[1/5] Building Text Encoder (dynamic sequence)..."
trtexec --onnx="$ONNX_DIR/smolvlm_text.onnx" \
        --saveEngine="$ENGINE_DIR/smolvlm_text.engine" \
        --minShapes=tokens:1x1 \
        --optShapes=tokens:1x48 \
        --maxShapes=tokens:4x128 \
        $PRECISION_FLAGS \
        --useCudaGraph \
        --builderOptimizationLevel=5 \
        --verbose 2>&1 | tee "$ENGINE_DIR/text_build.log"

# 2. Vision Encoder - 动态图像尺寸
echo ""
echo "[2/5] Building Vision Encoder (dynamic image size)..."
trtexec --onnx="$ONNX_DIR/smolvlm_vision.onnx" \
        --saveEngine="$ENGINE_DIR/smolvlm_vision.engine" \
        --minShapes=image:1x3x224x224 \
        --optShapes=image:1x3x512x512 \
        --maxShapes=image:4x3x1024x1024 \
        $PRECISION_FLAGS \
        --useCudaGraph \
        --builderOptimizationLevel=5 \
        --verbose 2>&1 | tee "$ENGINE_DIR/vision_build.log"

# 3. State Projector - 静态
echo ""
echo "[3/5] Building State Projector..."
trtexec --onnx="$ONNX_DIR/state_projector.onnx" \
        --saveEngine="$ENGINE_DIR/state_projector.engine" \
        $PRECISION_FLAGS \
        --useCudaGraph \
        2>&1 | tee "$ENGINE_DIR/state_build.log"

# 4. Prefill Stage - 动态序列
echo ""
echo "[4/5] Building Prefill Stage (dynamic sequence)..."
trtexec --onnx="$ONNX_DIR/smolvlm_expert_prefill.onnx" \
        --saveEngine="$ENGINE_DIR/smolvlm_expert_prefill.engine" \
        --minShapes=vlm_embeds:1x50x960,attention_mask:1x50x50,position_ids:1x50 \
        --optShapes=vlm_embeds:1x213x960,attention_mask:1x213x213,position_ids:1x213 \
        --maxShapes=vlm_embeds:4x500x960,attention_mask:4x500x500,position_ids:4x500 \
        $PRECISION_FLAGS \
        --useCudaGraph \
        --builderOptimizationLevel=5 \
        --verbose 2>&1 | tee "$ENGINE_DIR/prefill_build.log"

# 5. Action Output Projector
echo ""
echo "[5/5] Building Action Output Projector..."
trtexec --onnx="$ONNX_DIR/action_out_projector.onnx" \
        --saveEngine="$ENGINE_DIR/action_out_projector.engine" \
        --minShapes=action:1x1x720 \
        --optShapes=action:1x50x720 \
        --maxShapes=action:4x100x720 \
        $PRECISION_FLAGS \
        --useCudaGraph \
        2>&1 | tee "$ENGINE_DIR/action_build.log"

echo ""
echo "=========================================="
echo "✅ All engines built successfully!"
echo "=========================================="
ls -lh "$ENGINE_DIR"/*.engine