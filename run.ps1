# run.ps1 - run things with the project's Python, no activation needed. Use via run.bat:
#   .\run.bat test             run all tests        (.\run.bat test -k rules   for one part)
#   .\run.bat try              interactive demo     (.\run.bat try --no-embed  without the model)
#   .\run.bat tune             Phase 3 threshold tuning
#   .\run.bat eval             Phase 5 test-set evaluation (rules + embedding)
#   .\run.bat all              test -> tune -> eval, in the right order
#   .\run.bat python FILE      run any script with the project's Python
# No param() block on purpose: extra arguments such as -k or --no-embed must pass straight through.
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Task = "help"
if ($args.Count -gt 0) { $Task = [string]$args[0] }
$Rest = @()
if ($args.Count -gt 1) { $Rest = $args[1..($args.Count - 1)] }

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "No environment yet - run setup.bat first." -ForegroundColor Yellow
    exit 1
}
$env:HF_HOME    = Join-Path $Root ".cache\hf"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
# Model already downloaded -> stay offline (no Hugging Face check on every load = much faster).
if (Test-Path (Join-Path $Root ".cache\hf\hub\models--sentence-transformers--all-MiniLM-L6-v2")) {
    $env:HF_HUB_OFFLINE = "1"
}
$env:PYTHONPATH = Join-Path $Root "src"

switch ($Task) {
    "test"   { & $Py -m pytest -q @Rest }
    "try"    { & $Py scripts\try_it.py @Rest }
    "tune"   { & $Py scripts\tune_embed.py @Rest }
    "eval"   { & $Py eval\run_intent_eval.py @Rest }
    "all"    {
        & $Py -m pytest -q;              if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $Py scripts\tune_embed.py;     if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $Py eval\run_intent_eval.py
    }
    "app"       { & $Py -m streamlit run app\streamlit_app.py @Rest }
    "kg"        { & $Py kg\load_kg.py @Rest }
    "templates" { & $Py scripts\check_templates.py @Rest }
    "qa"        { & $Py eval\run_qa_eval.py @Rest }
    "llm"       { & $Py eval\run_llm_eval.py @Rest }
    "explain"   { & $Py eval\run_explain_eval.py @Rest }
    "raters"    { & $Py eval\make_rater_sheet.py @Rest }
    "export-model" { & $Py scripts\export_m1_model.py @Rest }
    "python" { & $Py @Rest }
    default  { Write-Host "Usage: .\run.bat app | test | kg | templates | qa | llm | explain | raters | try | tune | eval | all | python FILE"; exit 0 }
}
exit $LASTEXITCODE
