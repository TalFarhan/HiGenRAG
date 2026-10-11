Set-Location "C:\Users\TAL SHAUL\Documents\agents_pro"
Add-Type -Namespace W -Name Q -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.Q]::SetThreadExecutionState([uint32]2147483649) | Out-Null
$py = ".\venv\Scripts\python.exe"
$out = "output_experiments\anchor_fusion"
$log = "output_experiments\run_queue.log"
function Note($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Out-File -Append -Encoding utf8 $log }

Note "anchor_fusion scifact start"
& $py -u scripts\experiment_anchor_fusion.py --dataset scifact --qdrant-vectors --methods fixed_token llm_boundary semantic_gmm_local_multi *> "$out\run_scifact.log"
Note "anchor_fusion scifact exit $LASTEXITCODE"

Note "anchor_fusion fiqa start"
& $py -u scripts\experiment_anchor_fusion.py --dataset fiqa --qdrant-vectors --concat-stored-only *> "$out\run_fiqa.log"
Note "anchor_fusion fiqa exit $LASTEXITCODE"

[W.Q]::SetThreadExecutionState([uint32]2147483648) | Out-Null
Note "anchor_fusion queue done"
