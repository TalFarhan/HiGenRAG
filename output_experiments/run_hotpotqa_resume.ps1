Set-Location "C:\Users\TAL SHAUL\Documents\agents_pro"
Add-Type -Namespace W -Name Q -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.Q]::SetThreadExecutionState([uint32]2147483649) | Out-Null
$py = ".\venv\Scripts\python.exe"
$log = "output_experiments\run_queue.log"
function Note($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Out-File -Append -Encoding utf8 $log }

Note "hotpotqa eval resume start"
& $py -u -m src.pipeline.run_comparison --dataset hotpotqa --skip-corpus --skip-chunking --skip-enrichment --skip-indexing --mode all *> "output_experiments\run_hotpotqa_resume.log"
Note "hotpotqa eval resume exit $LASTEXITCODE"

[W.Q]::SetThreadExecutionState([uint32]2147483648) | Out-Null
Note "hotpotqa queue done"
