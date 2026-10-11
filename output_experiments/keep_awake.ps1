param([int[]]$Pids)
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
while (Get-Process -Id $Pids -ErrorAction SilentlyContinue) {
    [W.P]::SetThreadExecutionState([uint32]2147483649) | Out-Null
    Start-Sleep 60
}
[W.P]::SetThreadExecutionState([uint32]2147483648) | Out-Null
