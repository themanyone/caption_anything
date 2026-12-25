#!/usr/bin/env python
# -*- coding: utf-8 -*-
##
## Copyright 2024 Henry Kroll <nospam@thenerdshow.com>
##
## This program is free software; you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published by
## the Free Software Foundation; either version 2 of the License, or
## (at your option) any later version.
##
## This program is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
## GNU General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with this program; if not, write to the Free Software
## Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
## MA 02110-1301, USA.
##
## Gtk includes
import gi
gi.require_version('Gtk', '4.0')
gi.require_version('Adw', '1')
from gi.repository import Adw
import sys, os
from interface import MainWindow

from gradio_client import Client
import requests
client = None
client_type = None  # "gradio", "whisper-cpp", or None (not yet detected)
whisper_port = None
task = "transcribe"

class cpWindow(MainWindow):
    def transcribe(self, f, start_time, end_time):
        global client, client_type, whisper_port
        if client_type is None:
            try:
                r = requests.get("http://localhost:7860/", timeout=2)
                if "gradio" in r.text.lower():
                    client = Client("http://localhost:7860/")
                    client_type = "gradio"
                    self.captions_box.set_text("Connected to Gradio server: http://localhost:7860/")
            except Exception:
                pass
            if client_type is None:
                # Cycle through whisper.cpp ports: 8080 then 7777
                for port in (8080, 7777):
                    try:
                        requests.get(f"http://127.0.0.1:{port}/", timeout=2)
                        client_type = "whisper-cpp"
                        whisper_port = port
                        self.captions_box.set_text(f"Connected to whisper.cpp server: http://127.0.0.1:{port}")
                        break
                    except Exception:
                        pass
                if client_type is None:
                    self.captions_box.set_text("No Gradio server at localhost:7860 or whisper.cpp server on localhost:8080/7777")
                    return
        try:
            if client_type == "whisper-cpp":
                files = {'file': (f, open(f, 'rb'))}
                data = {'temperature': '0.2', 'response-format': 'json'}
                response = requests.post(f"http://127.0.0.1:{whisper_port}/inference", files=files, data=data)
                os.remove(f)
                result = [response.json()]
                text_chunk = result[0]['text'].strip()
            else:
                result = client.predict(f, task, False, api_name="/predict_1")
                text_chunk = result[0].strip()
                os.remove(f)
            # Show the captions
            if text_chunk not in ("you", "[BLANK_AUDIO]"):
                print(text_chunk)
                self.show_caption(text_chunk)
                self.text.append([start_time, end_time, text_chunk])
        except Exception as e:
            print("Exception:", e)

class MyApp(Adw.Application):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.connect('activate', self.on_activate)

    def on_activate(self, app):
        self.win = cpWindow(application=app)
        self.win.present()
        self.win.captions_box.set_text("Ready to transcribe.")

app = MyApp(application_id="com.comptune.rec")
app.run(sys.argv)
