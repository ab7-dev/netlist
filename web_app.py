"""
web_app.py — Interactive Web UI for Hand-Drawn Circuit Recognition.

Usage:
    python web_app.py
Then open http://localhost:5000 in your web browser!
"""

import os
import json
import base64
import cv2
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler

from ml_detector import detect_all_components
from ic_ocr import parse_ic_models_and_values
from pin_detector import detect_component_pins
from wire_tracer import build_electrical_nets, extract_wires_and_skeleton
from export_utils import build_final_json, assign_unique_ids
from run import draw_visualization

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hand-Drawn Circuit Component & Netlist Detector</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #0f172a;
            --panel: #1e293b;
            --accent: #38bdf8;
            --accent-hover: #0284c7;
            --text: #f8fafc;
            --text-dim: #94a3b8;
            --border: #334155;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }
        body { background: var(--bg); color: var(--text); padding: 20px; min-height: 100vh; }
        .container { max-width: 1200px; margin: 0 auto; }
        header { text-align: center; margin-bottom: 30px; }
        h1 { font-size: 2.2rem; background: linear-gradient(135deg, #38bdf8, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        p.subtitle { color: var(--text-dim); font-size: 1.05rem; margin-top: 6px; }
        
        .upload-area {
            background: var(--panel);
            border: 2px dashed var(--accent);
            border-radius: 16px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            transition: all 0.2s ease;
            margin-bottom: 30px;
        }
        .upload-area:hover { background: #26334d; border-color: #60a5fa; }
        .upload-icon { font-size: 48px; margin-bottom: 12px; }
        input[type="file"] { display: none; }
        
        .results-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; display: none; }
        @media (max-width: 768px) { .results-grid { grid-template-columns: 1fr; } }
        
        .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 20px; }
        .card h2 { font-size: 1.2rem; margin-bottom: 14px; color: var(--accent); display: flex; align-items: center; gap: 8px; }
        img.preview { width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--border); }
        pre.json-box { background: #090d16; color: #38bdf8; padding: 16px; border-radius: 10px; font-family: monospace; font-size: 0.85rem; max-height: 500px; overflow-y: auto; white-space: pre-wrap; word-break: break-all; }
        .spinner { display: none; margin: 20px auto; border: 4px solid rgba(255,255,255,0.1); border-left-color: var(--accent); border-radius: 50%; width: 40px; height: 40px; animation: spin 1s linear infinite; }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>⚡ Hand-Drawn Circuit Recognition AI</h1>
            <p class="subtitle">Pixel-Accurate Wire Tracing, Component Pin Placement & Electrical Net Generation</p>
        </header>

        <div class="upload-area" id="dropZone" onclick="document.getElementById('fileInput').click()">
            <div class="upload-icon">📷</div>
            <h3>Click or Drag & Drop your Hand-Drawn Circuit Image</h3>
            <p style="color: var(--text-dim); margin-top: 8px; font-size: 0.9rem;">Supports JPG, PNG, WEBP (Photo of your drawing)</p>
            <input type="file" id="fileInput" accept="image/*" onchange="handleFileSelect(event)">
        </div>

        <div class="spinner" id="spinner"></div>

        <div class="results-grid" id="resultsGrid">
            <div class="card">
                <h2>🔍 Detected Diagram Visualization</h2>
                <img id="visualImage" class="preview" src="" alt="Detected Diagram">
            </div>
            <div class="card">
                <h2>📋 Extracted Netlist JSON</h2>
                <pre class="json-box" id="jsonOutput"></pre>
            </div>
        </div>
    </div>

    <script>
        const dropZone = document.getElementById('dropZone');
        
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, e => { e.preventDefault(); e.stopPropagation(); }, false);
        });

        dropZone.addEventListener('drop', e => {
            const files = e.dataTransfer.files;
            if (files.length) uploadFile(files[0]);
        });

        function handleFileSelect(event) {
            const files = event.target.files;
            if (files.length) uploadFile(files[0]);
        }

        function uploadFile(file) {
            document.getElementById('spinner').style.display = 'block';
            document.getElementById('resultsGrid').style.display = 'none';

            const reader = new FileReader();
            reader.onload = function(e) {
                const base64Data = e.target.result.split(',')[1];
                fetch('/detect', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ image_data: base64Data })
                })
                .then(res => res.json())
                .then(data => {
                    document.getElementById('spinner').style.display = 'none';
                    document.getElementById('resultsGrid').style.display = 'grid';
                    document.getElementById('visualImage').src = 'data:image/png;base64,' + data.vis_image;
                    document.getElementById('jsonOutput').textContent = JSON.stringify(data.result, null, 2);
                })
                .catch(err => {
                    document.getElementById('spinner').style.display = 'none';
                    alert('Error processing image: ' + err);
                });
            };
            reader.readAsDataURL(file);
        }
    </script>
</body>
</html>
"""

class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html')
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode('utf-8'))

    def do_POST(self):
        if self.path == '/detect':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            req_data = json.loads(post_data.decode('utf-8'))
            
            img_bytes = base64.b64decode(req_data['image_data'])
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            temp_path = "temp_uploaded_circuit.png"
            cv2.imwrite(temp_path, img)

            # Pipeline execution
            components, img_raw, binary = detect_all_components(temp_path)
            gray = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)
            components = parse_ic_models_and_values(components, gray)
            assign_unique_ids(components)

            # Spatially-correct pin detection
            _, skel_temp = extract_wires_and_skeleton(binary, components)
            for comp in components:
                comp["pins"] = detect_component_pins(comp, binary, skel_temp)

            nets, junctions, skel, wire_paths = build_electrical_nets(components, binary)
            result = build_final_json(components, nets)

            vis_out_path = "temp_vis.png"
            draw_visualization(img_raw, components, nets, junctions, wire_paths, vis_out_path)

            with open(vis_out_path, "rb") as f:
                vis_base64 = base64.b64encode(f.read()).decode('utf-8')

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            response = {"result": result, "vis_image": vis_base64}
            self.wfile.write(json.dumps(response).encode('utf-8'))


def main():
    port = 5000
    server = HTTPServer(('0.0.0.0', port), RequestHandler)
    print(f"Server started! Open http://localhost:{port} in your browser.", flush=True)
    server.serve_forever()

if __name__ == "__main__":
    main()
