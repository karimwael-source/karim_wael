#!/usr/bin/env python3
"""Simple HTTP server to test frontend HTML and CSS"""
import os
from http.server import HTTPServer, SimpleHTTPRequestHandler

# Set the working directory
project_dir = r'c:\Users\HD  TECH\Desktop\final_201_pf' + "'"
os.chdir(project_dir)

class MyRequestHandler(SimpleHTTPRequestHandler):
    def do_POST(self):
        """Handle POST requests by returning the HTML page"""
        content_length = int(self.headers.get('Content-Length', 0))
        self.rfile.read(content_length)  # Read and discard the POST data
        
        # Send response
        self.send_response(200)
        self.send_header('Content-type', 'text/html')
        self.end_headers()
        
        # Return the index.html file
        with open('templates/index.html', 'rb') as f:
            self.wfile.write(f.read())
    
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
        return super().end_headers()

if __name__ == '__main__':
    server = HTTPServer(('localhost', 8000), MyRequestHandler)
    print("Server running at http://localhost:8000/templates/index.html")
    print("Press Ctrl+C to stop")
    server.serve_forever()
