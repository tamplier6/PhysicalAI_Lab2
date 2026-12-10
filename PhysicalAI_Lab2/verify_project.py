
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = 'Отчёт_ЛР2_Колядин_Игорь_Алексеевич_ИДБ-23-11.docx'
FILES = [
    'train.py', 'config.py', 'device_utils.py', 'inference.py',
    'collect_results.py', 'run_experiments.sh', 'README.md', REPORT,
    'environment/Dockerfile.cpu', 'environment/Dockerfile',
    'scripts/run_container.sh', 'tests/test_sanity.py',
    'tests/test_artifacts.py', 'tests/test_results.py',
    'sync_report_results.py', 'results/observations.csv', 'results/comparison.csv',
]


def main():
    missing = [f for f in FILES if not (ROOT/f).is_file()]
    proc = subprocess.run(
        [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
        cwd=ROOT, capture_output=True, text=True,
    )
    stdout = 'Команда: python -m unittest discover -s tests -v\n' + proc.stdout + proc.stderr
    result_path = ROOT/'results'/'verification_console.log'
    result_path.parent.mkdir(exist_ok=True)
    result_path.write_text(stdout, encoding='utf-8')
    report = {
        'kind': 'static_verification_not_training',
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.version.split()[0],
        'files_expected': len(FILES),
        'files_missing': missing,
        'tests_returncode': proc.returncode,
        'passed': not missing and proc.returncode == 0,
        'note': 'Проверены файлы и модульные тесты; PPO-обучение этим тестом не выполняется.',
    }
    (ROOT/'results'/'verification.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8'
    )
    print('Проверка файлов:', 'OK' if not missing else 'Отсутствуют '+str(missing))
    print(stdout)
    print('Итог:', 'PASS' if report['passed'] else 'FAIL')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
