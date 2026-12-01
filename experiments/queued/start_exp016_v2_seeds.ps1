# Starts Experiment 016 version 2 (seeds 2 and 3, Moderate and CCS on CIFAR-100).
# Planned by the Windows scheduled task "growingNN exp016 v2"; can also be run by hand.
Set-Location 'D:\repos\growingNN_pytorch-2'
$output = 'experiments\output\train_cifar10\runs\exp016_simulation_set_methods\v2'
New-Item -ItemType Directory -Force $output | Out-Null
$gpu = Join-Path $output 'gpu_at_start.txt'
"Started $(Get-Date -Format s)" | Out-File $gpu -Encoding utf8
nvidia-smi | Out-File $gpu -Append -Encoding utf8
Get-Content $gpu
python -u experiments/queued/train_cifar100_exp016_v2_seeds.py
