#!/usr/bin/env python3
"""Simple HTTP server for the Fraud Detection API Tester"""

import http.server
import socketserver
import os

PORT = 8000
Handler = http.server.SimpleHTTPRequestHandler

# Change to the script directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # Use script directory (project root)

print('\n' + '='*70)
print('FRAUD DETECTION API TESTER - WEB SERVER')
print('='*70)
print(f'\n🚀 Server running at: http://localhost:{PORT}/api_tester.html')
print('\n' + '='*70 + '\n')

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\n\n✓ Server stopped')
