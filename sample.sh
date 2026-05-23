#!/bin/bash

# Check if running with bash
if [ -z "$BASH_VERSION" ]; then
    echo "Error: This script must be run with bash, not sh or another shell."
    echo "Try running: bash $0"
    exit 1
fi

# Array of scripts to run
# scripts=(
#     "cmds/gaussian_blur.sh"
#     "cmds/hdr.sh"
#     "cmds/inpainting_rand.sh"
#     "cmds/inpainting.sh"
#     "cmds/motion_blur.sh"
#     "cmds/nonlinear_blur.sh"
#     "cmds/phase_retrieval.sh"
#     "cmds/sr.sh"
#     "cmds/quantization.sh"
#     "cmds/jpeg.sh"
# )

scripts=(
    "cmds/sr.sh"
)
# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "Error: conda command not found. Please ensure conda is installed."
    exit 1
fi

# Loop through each script and run it in a new screen session
for script in "${scripts[@]}"; do
    # Check if the script exists
    if [ ! -f "$script" ]; then
        echo "Error: Script $script not found. Skipping."
        continue
    fi

    # Extract the script name for the screen session
    session_name=$(basename "$script" .sh)
    
    # Create a new detached screen session, activate conda environment, and run the script
    screen -dmS "$session_name" bash -c "source $(conda info --base)/etc/profile.d/conda.sh && conda activate lmaps && bash $script"
    
    echo "Started $script in screen session: $session_name"
done

echo "All scripts are running in separate screen sessions with lmaps environment activated."
echo "To view a session, use: screen -r session_name"
echo "To list all sessions, use: screen -ls"
