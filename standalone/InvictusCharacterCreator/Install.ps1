param([string]$ModDirectory = (Join-Path $env:USERPROFILE 'Documents/Paradox Interactive/Imperator/mod'))
$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$destination = Join-Path $ModDirectory 'InvictusCharacterCreator'
$launcherPath = Join-Path $ModDirectory 'InvictusCharacterCreator.mod'
$existingIds = @( @(
    foreach ($metadataPath in @((Join-Path $destination 'descriptor.mod'), $launcherPath)) {
        if (Test-Path -LiteralPath $metadataPath) {
            $metadata = Get-Content -LiteralPath $metadataPath -Raw
            if ($metadata -match '(?m)^\s*remote_file_id\s*=\s*"(\d+)"') { $Matches[1] }
        }
    }
) | Select-Object -Unique )
if (@($existingIds).Count -gt 1) { throw 'The installed descriptors contain different Workshop IDs. Resolve that mismatch before reinstalling.' }
if ($existingIds -contains '3849248151') { throw "The installed metadata contains the mounted-units Workshop ID. This installer will not reuse it for the character creator." }
New-Item -ItemType Directory -Force -Path $destination | Out-Null
foreach ($entry in @('common','decisions','events','gfx','gui','localization','thumbnail.png','README.md','WORKSHOP.txt','TESTING.md','VALIDATION.md','GETTING_STARTED.md','COVER_CREDITS.md','BUILD.json')) {
    Copy-Item -LiteralPath (Join-Path $source $entry) -Destination $destination -Recurse -Force
}
$launcher = (Get-Content -LiteralPath (Join-Path $source 'descriptor.mod') -Raw).TrimEnd()
if (@($existingIds).Count -eq 1) { $launcher += "`nremote_file_id=`"$existingIds`"" }
[IO.File]::WriteAllText((Join-Path $destination 'descriptor.mod'), "$launcher`n", [Text.UTF8Encoding]::new($false))
$launcher += "`npath=`"$($destination.Replace('\','/'))`"`n"
[IO.File]::WriteAllText($launcherPath, $launcher, [Text.UTF8Encoding]::new($false))
Write-Output "Installed: $destination"
Write-Output "Restart the launcher/game and enable Zorgo's Character Creator after Imperator: Invictus. See GETTING_STARTED.md for testing instructions."
