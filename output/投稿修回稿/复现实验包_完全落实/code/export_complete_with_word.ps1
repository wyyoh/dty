param(
    [Parameter(Mandatory = $true)][string]$ManuscriptInput,
    [Parameter(Mandatory = $true)][string]$ManuscriptOutput,
    [Parameter(Mandatory = $true)][string]$ResponseInput,
    [Parameter(Mandatory = $true)][string]$ResponseOutput
)

$ErrorActionPreference = "Stop"

$word = $null
$document = $null

function Export-WordDocument {
    param(
        [Parameter(Mandatory = $true)][string]$InputPath,
        [Parameter(Mandatory = $true)][string]$OutputPath,
        [Parameter(Mandatory = $true)]$WordApplication
    )
    $script:document = $WordApplication.Documents.Open($InputPath, $false, $false)
    foreach ($story in $script:document.StoryRanges) {
        $range = $story
        while ($null -ne $range) {
            if ($range.Fields.Count -gt 0) {
                $range.Fields.Update() | Out-Null
            }
            $range = $range.NextStoryRange
        }
    }
    if ($script:document.OMaths.Count -gt 0) {
        for ($index = 1; $index -le $script:document.OMaths.Count; $index++) {
            $script:document.OMaths.Item($index).BuildUp()
        }
    }
    $script:document.Repaginate()
    $script:document.Save()
    $script:document.ExportAsFixedFormat(
        $OutputPath, 17, $false, 0, 0, 1, 999, 0,
        $true, $true, 1, $true, $true, $false
    )
    $script:document.Close(0)
    $script:document = $null
}

try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0

    $manuscript = (Resolve-Path $ManuscriptInput).Path
    $response = (Resolve-Path $ResponseInput).Path
    Export-WordDocument -InputPath $manuscript -OutputPath $ManuscriptOutput -WordApplication $word
    Export-WordDocument -InputPath $response -OutputPath $ResponseOutput -WordApplication $word
}
finally {
    if ($null -ne $document) {
        $document.Close(0)
    }
    if ($null -ne $word) {
        $word.Quit()
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
