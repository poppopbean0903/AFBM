#!/usr/bin/env bash
set -e

# 检查库是否已安装
echo ":: Checking installed packages..."
echo ""

missing_packages=()
lm_eval_installed=false
opencompass_installed=false
evalplus_installed=false
evalscope_installed=false

# 检查 lm_eval
if python -c "import lm_eval" 2>/dev/null; then
    echo "✓ lm-evaluation-harness installed"
    lm_eval_installed=true
else
    echo "✗ lm-evaluation-harness not installed"
    missing_packages+=("lm-evaluation-harness")
fi

# # 检查 opencompass
# if python -c "import opencompass" 2>/dev/null; then
#     echo "✓ opencompass installed"
#     opencompass_installed=true
# else
#     echo "✗ opencompass not installed"
#     missing_packages+=("opencompass")
# fi

# 检查 evalplus
if python -c "import evalplus" 2>/dev/null; then
    echo "✓ evalplus installed"
    evalplus_installed=true
else
    echo "✗ evalplus not installed"
    missing_packages+=("evalplus")
fi

# 检查 evalscope
if python -c "import evalscope" 2>/dev/null; then
    echo "✓ evalscope installed"
    evalscope_installed=true
else
    echo "✗ evalscope not installed"
    missing_packages+=("evalscope")
fi

echo ""
if [ ${#missing_packages[@]} -eq 0 ]; then
    echo "✓ All packages already installed!"
    exit 0
else
    echo "Missing packages: ${missing_packages[*]}"
    echo "Proceeding with installation..."
    echo ""
fi

# 目录说明
echo ":: Installing evaluation frameworks"

# Optionally create & activate a virtual environment
# python3 -m venv eval-env
# source eval-env/bin/activate

if [ "$lm_eval_installed" = false ]; then
    echo "=== Installing lm-evaluation-harness (lm_eval) ==="
    pip install git+https://github.com/EleutherAI/lm-evaluation-harness.git
    echo "=== Installing lm_eval backends ==="
    pip install "lm_eval[hf,vllm,api]"
fi

if [ "$opencompass_installed" = false ]; then
    echo "=== Installing OpenCompass ==="
    pip install -U opencompass
    # pip install "opencompass[full]"
    # pip install "opencompass[lmdeploy]"
    # pip install "opencompass[api]"
fi

if [ "$evalplus_installed" = false ]; then
    echo "=== Installing EvalPlus ==="
    pip install evalplus
fi

if [ "$evalscope_installed" = false ]; then
    echo "=== Installing EvalScope ==="
    pip install evalscope
    pip install 'evalscope[perf]'
    pip install 'evalscope[app]'
    pip install 'evalscope[opencompass]'
fi

echo "==> All evaluation frameworks installed! 🎉"
echo "You can now run benchmarking using run_benchmarks.sh"
