param([Parameter(Mandatory)][int]$ProcessId, [ValidateSet("suspend", "resume")][string]$Action = "suspend")
Add-Type -Namespace N -Name T -MemberDefinition @'
[DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr h);
[DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h);
'@
$p = Get-Process -Id $ProcessId
if ($Action -eq "suspend") { [N.T]::NtSuspendProcess($p.Handle) } else { [N.T]::NtResumeProcess($p.Handle) }
