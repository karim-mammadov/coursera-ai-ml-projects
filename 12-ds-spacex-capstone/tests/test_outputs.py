import json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]

def test_model_results():
    d = json.load(open(R / 'outputs/model_results.json'))
    assert d['best_model'] in d['models']
    assert all(0 <= v['test_accuracy'] <= 1 for v in d['models'].values())

def test_report_exists():
    assert (R / 'Data_Science_Capstone_Project_Report.pdf').stat().st_size > 10000

