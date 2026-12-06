# Builds the Part 1 report PDF under the submission name.
# Run from this folder: .\build-report.ps1
$job = 'Szymon-Swiderski-NCN-Raport-1'
$pdf = "$job.pdf"
Remove-Item $pdf -ErrorAction SilentlyContinue
pdflatex -interaction=nonstopmode "-jobname=$job" progress-report-01.tex | Out-Null
pdflatex -interaction=nonstopmode "-jobname=$job" progress-report-01.tex | Out-Null
Remove-Item "$job.aux", "$job.log" -ErrorAction SilentlyContinue
if (Test-Path $pdf) { Write-Output "Built $pdf" } else { Write-Output "Build failed: $pdf was not created" }
