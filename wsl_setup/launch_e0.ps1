# Chạy E0 baseline trong WSL bằng một tiến trình riêng (không phụ thuộc cửa sổ nào),
# và giữ máy không tự ngủ (SetThreadExecutionState) cho đến khi chạy xong. Không đổi cài đặt nguồn của Windows.
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$log = "D:\FPTU\Capstone\test\wsl_setup\launch_e0.log"
"BẮT ĐẦU $(Get-Date -Format s)" | Out-File $log -Encoding utf8
wsl.exe -d Ubuntu-22.04 -- bash -lc "tr -d '\r' < /mnt/d/FPTU/Capstone/test/wsl_setup/run_e0.sh > /tmp/run_e0.sh && bash /tmp/run_e0.sh"
"KẾT THÚC mã $LASTEXITCODE lúc $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
