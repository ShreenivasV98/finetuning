import os
import json
from typing import Dict, Any

def generate_eval_report(report_data: Dict[str, Any], output_path: str):
    """
    Generates a premium HTML evaluation report and prints a summary to the console.
    """
    task = report_data.get("task", "n/a")
    samples_count = report_data.get("samples_evaluated", 0)
    experiment = report_data.get("experiment", "n/a")
    
    # 1. Generate console print
    print("\n" + "=" * 60)
    print(f" LLM-Surgery Evaluation Report: {experiment}")
    print(f" Task: {task.upper()} | Samples: {samples_count}")
    print("=" * 60)
    
    metrics = report_data.get("metrics", {})
    base_m = metrics.get("base", {})
    ft_m = metrics.get("fine_tuned", {})
    
    print(f" {'Metric':<20} | {'Base Model':<12} | {'Fine-tuned':<12} | {'Delta (%)'}")
    print("-" * 60)
    for k in base_m.keys():
        bv = base_m.get(k, 0.0)
        fv = ft_m.get(k, 0.0)
        if isinstance(bv, (int, float)) and isinstance(fv, (int, float)):
            delta = f"{((fv - bv) / bv * 100):+.1f}%" if bv != 0 else "+0.0%"
            print(f" {k:<20} | {bv:<12.4f} | {fv:<12.4f} | {delta}")
            
    print("-" * 60)
    base_l = report_data.get("latency_ms", {}).get("base", {})
    ft_l = report_data.get("latency_ms", {}).get("fine_tuned", {})
    print(f" Latency p50 (ms)    | {base_l.get('p50', 0):<12} | {ft_l.get('p50', 0):<12}")
    print(f" Latency p95 (ms)    | {base_l.get('p95', 0):<12} | {ft_l.get('p95', 0):<12}")
    print("=" * 60 + "\n")

    # 2. Write interactive HTML
    # We will build a template using Jinja or standard string formatting
    rows_html = ""
    for idx, sample in enumerate(report_data.get("samples", [])):
        rows_html += f"""
        <div class="sample-card">
            <div class="sample-header">Sample #{idx+1}</div>
            <div class="sample-body">
                <div class="prompt-box">
                    <strong>Prompt:</strong>
                    <pre>{sample.get('prompt')}</pre>
                </div>
                <div class="comparison-grid">
                    <div class="response-box base-response">
                        <strong>Base Model Response:</strong>
                        <pre>{sample.get('base_response')}</pre>
                    </div>
                    <div class="response-box ft-response">
                        <strong>Fine-tuned Response:</strong>
                        <pre>{sample.get('ft_response')}</pre>
                    </div>
                </div>
                <div class="ground-truth-box">
                    <strong>Ground Truth:</strong>
                    <pre>{sample.get('ground_truth')}</pre>
                </div>
            </div>
        </div>
        """

    metrics_rows = ""
    for k in base_m.keys():
        bv = base_m.get(k, 0.0)
        fv = ft_m.get(k, 0.0)
        if isinstance(bv, (int, float)) and isinstance(fv, (int, float)):
            delta = ((fv - bv) / bv * 100) if bv != 0 else 0
            delta_class = "delta-positive" if delta >= 0 else "delta-negative"
            delta_str = f"{delta:+.1f}%"
            metrics_rows += f"""
            <tr>
                <td>{k}</td>
                <td>{bv:.4f}</td>
                <td>{fv:.4f}</td>
                <td class="{delta_class}">{delta_str}</td>
            </tr>
            """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LLM-Surgery Evaluation Report - {experiment}</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@400;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-color: #0b0f19;
            --card-bg: #111827;
            --text-color: #f3f4f6;
            --text-muted: #9ca3af;
            --accent-color: #6366f1;
            --success: #10b981;
            --error: #ef4444;
            --border-color: #1f2937;
        }}
        body {{
            background-color: var(--bg-color);
            color: var(--text-color);
            font-family: 'Inter', sans-serif;
            margin: 0;
            padding: 40px 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1, h2, h3 {{
            font-family: 'Outfit', sans-serif;
            margin-top: 0;
        }}
        .header {{
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 20px;
            margin-bottom: 40px;
        }}
        .header h1 {{
            color: var(--text-color);
            font-size: 2.5rem;
            margin-bottom: 5px;
        }}
        .header p {{
            color: var(--text-muted);
            margin: 0;
        }}
        .dashboard-grid {{
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
            margin-bottom: 40px;
        }}
        .card {{
            background-color: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 24px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
        }}
        th, td {{
            padding: 12px 16px;
            border-bottom: 1px solid var(--border-color);
        }}
        th {{
            color: var(--text-muted);
            font-weight: 600;
        }}
        .delta-positive {{
            color: var(--success);
            font-weight: bold;
        }}
        .delta-negative {{
            color: var(--error);
            font-weight: bold;
        }}
        .sample-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            margin-bottom: 24px;
            overflow: hidden;
        }}
        .sample-header {{
            background-color: var(--border-color);
            padding: 12px 24px;
            font-weight: bold;
            font-size: 1.1rem;
        }}
        .sample-body {{
            padding: 24px;
        }}
        .prompt-box, .ground-truth-box {{
            background-color: #030712;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 16px;
            margin-bottom: 16px;
        }}
        .comparison-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 16px;
        }}
        .response-box {{
            border-radius: 8px;
            padding: 16px;
            border: 1px solid var(--border-color);
        }}
        .base-response {{
            background-color: #1e1e1e;
        }}
        .ft-response {{
            background-color: #111e1f;
            border-color: #0e3d36;
        }}
        pre {{
            white-space: pre-wrap;
            word-wrap: break-word;
            margin: 8px 0 0 0;
            font-family: 'Courier New', Courier, monospace;
            font-size: 0.9rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>LLM-Surgery Evaluation Report</h1>
            <p>Experiment: <strong>{experiment}</strong> | Task: <strong>{task}</strong> | Dataset Samples: <strong>{samples_count}</strong></p>
        </div>

        <div class="dashboard-grid">
            <div class="card">
                <h3>Task Performance Comparison</h3>
                <table>
                    <thead>
                        <tr>
                            <th>Metric</th>
                            <th>Base Model</th>
                            <th>Fine-Tuned Adapter</th>
                            <th>Improvement</th>
                        </tr>
                    </thead>
                    <tbody>
                        {metrics_rows}
                    </tbody>
                </table>
            </div>
            
            <div class="card">
                <h3>Inference Latency</h3>
                <table>
                    <thead>
                        <tr>
                            <th>Metric</th>
                            <th>Base</th>
                            <th>Fine-Tuned</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>p50 Latency</td>
                            <td>{base_l.get('p50', 0)} ms</td>
                            <td>{ft_l.get('p50', 0)} ms</td>
                        </tr>
                        <tr>
                            <td>p95 Latency</td>
                            <td>{base_l.get('p95', 0)} ms</td>
                            <td>{ft_l.get('p95', 0)} ms</td>
                        </tr>
                        <tr>
                            <td>Average Latency</td>
                            <td>{base_l.get('avg', 0)} ms</td>
                            <td>{ft_l.get('avg', 0)} ms</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>

        <h2>Generative Comparison Output</h2>
        {rows_html}
    </div>
</body>
</html>
"""
    with open(output_path, "w") as hf:
        hf.write(html_content)
    
    print(f"[*] Interactive HTML report compiled successfully at: {output_path}")
