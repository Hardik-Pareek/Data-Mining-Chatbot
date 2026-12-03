# Connect an Android phone over ADB Wi-Fi and forward the local Gradio port.
# Run after USB debugging is enabled and the phone is connected by USB once.

param(
    [Parameter(Mandatory = $true)]
    [string]$PhoneIp,

    [int]$AdbTcpPort = 5555,
    [int]$BackendPort = 7860,
    [string]$Adb = "adb"
)

$ErrorActionPreference = "Stop"

function Invoke-Adb {
    param([string[]]$Arguments)
    & $Adb @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "adb $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

Write-Host "Enabling ADB over TCP/IP on the phone..."
Invoke-Adb -Arguments @("tcpip", "$AdbTcpPort")

Write-Host "Connecting to $PhoneIp`:$AdbTcpPort ..."
Invoke-Adb -Arguments @("connect", "$PhoneIp`:$AdbTcpPort")
Invoke-Adb -Arguments @("devices")

Write-Host "Forwarding pc localhost:$BackendPort to the phone..."
Invoke-Adb -Arguments @("reverse", "tcp:$BackendPort", "tcp:$BackendPort")

Write-Host ""
Write-Host "Done. On the phone browser, open:"
Write-Host "http://localhost:$BackendPort"
Write-Host ""
Write-Host "Make sure the backend is running on this PC:"
Write-Host "python app.py"
