$ErrorActionPreference = 'Stop'

function Convert-SecureValueToPlainText {
    param([Parameter(Mandatory = $true)][System.Security.SecureString]$SecureValue)
    return [System.Net.NetworkCredential]::new('', $SecureValue).Password
}

function Replace-IniSection {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$SectionName,
        [Parameter(Mandatory = $true)][string[]]$Entries
    )

    $keptLines = [System.Collections.Generic.List[string]]::new()
    if (Test-Path -LiteralPath $Path) {
        $existingText = [System.IO.File]::ReadAllText($Path)
        $skipTargetSection = $false
        foreach ($line in ($existingText -split "`r?`n")) {
            if ($line -match '^\s*\[([^\]]+)\]\s*$') {
                $skipTargetSection = ($Matches[1] -eq $SectionName)
                if (-not $skipTargetSection) { $keptLines.Add($line) }
            } elseif (-not $skipTargetSection) {
                $keptLines.Add($line)
            }
        }
    }

    $preservedText = ($keptLines -join [Environment]::NewLine).TrimEnd()
    if ($preservedText.Length -gt 0) {
        $preservedText += [Environment]::NewLine + [Environment]::NewLine
    }
    $sectionText = '[' + $SectionName + ']' + [Environment]::NewLine + ($Entries -join [Environment]::NewLine) + [Environment]::NewLine
    $encoding = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::WriteAllText($Path, $preservedText + $sectionText, $encoding)
}

$awsConfigDirectory = Join-Path $env:USERPROFILE '.aws'
$credentialsPath = Join-Path $awsConfigDirectory 'credentials'
$configPath = Join-Path $awsConfigDirectory 'config'
New-Item -ItemType Directory -Path $awsConfigDirectory -Force | Out-Null

$secureAccessKey = Read-Host 'Paste the temporary AWS Access Key ID from the active Learner Lab' -AsSecureString
$secureSecretKey = Read-Host 'Paste the temporary AWS Secret Access Key from the active Learner Lab' -AsSecureString
$secureSessionToken = Read-Host 'Paste the temporary AWS Session Token from the active Learner Lab' -AsSecureString
$accessKey = $null
$secretKey = $null
$sessionToken = $null

try {
    $accessKey = Convert-SecureValueToPlainText $secureAccessKey
    $secretKey = Convert-SecureValueToPlainText $secureSecretKey
    $sessionToken = Convert-SecureValueToPlainText $secureSessionToken

    if ([string]::IsNullOrWhiteSpace($accessKey) -or
        [string]::IsNullOrWhiteSpace($secretKey) -or
        [string]::IsNullOrWhiteSpace($sessionToken)) {
        throw 'All three temporary Learner Lab values are required.'
    }
    if (($accessKey + $secretKey + $sessionToken) -match '[\r\n]') {
        throw 'Credential values must each be a single line.'
    }

    Replace-IniSection -Path $credentialsPath -SectionName 'xbd-project' -Entries @(
        "aws_access_key_id = $accessKey",
        "aws_secret_access_key = $secretKey",
        "aws_session_token = $sessionToken"
    )
    Replace-IniSection -Path $configPath -SectionName 'profile xbd-project' -Entries @(
        'region = us-east-1',
        'output = json'
    )
    Write-Host 'AWS CLI profile xbd-project saved in your user profile. Credentials were not printed.'
    Write-Host 'Next, verify with: aws sts get-caller-identity --profile xbd-project --region us-east-1'
}
finally {
    $accessKey = $null
    $secretKey = $null
    $sessionToken = $null
    $secureAccessKey.Dispose()
    $secureSecretKey.Dispose()
    $secureSessionToken.Dispose()
}
