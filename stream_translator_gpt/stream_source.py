"""Resolve media with yt-dlp and stream decoded audio from FFmpeg."""

import os
import re
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urljoin

from yt_dlp import YoutubeDL
from yt_dlp.downloader import DashSegmentsFD, HttpFD, get_suitable_downloader
from yt_dlp.networking import Request
from yt_dlp.networking.exceptions import HTTPError, RequestError
from yt_dlp.postprocessor import PostProcessor
from yt_dlp.utils import DownloadError

from .common import SAMPLE_RATE, start_daemon_thread


def _absolute_urls(data, url):
    # FFmpeg resolves relative segment, key and map URLs against the local relay.
    def resolve(match):
        prefix, path = match.groups()
        return prefix + urljoin(url, path.decode()).encode()

    return re.sub(rb'(?m)(^|URI=")(?!#|https?://)([^"\r\n]+)', resolve, data)


@contextmanager
def _relay(ydl, url, headers, interval):
    lock = threading.Lock()
    stop_event = threading.Event()
    ready_event = threading.Event()
    manifest = None
    manifest_error = None

    def update_manifest():
        nonlocal manifest, manifest_error
        while not stop_event.is_set():
            new_manifest = None
            new_error = None
            try:
                with ydl.urlopen(Request(url, headers=headers)) as response:
                    new_manifest = _absolute_urls(response.read(), response.url)
            except HTTPError as error:
                error.close()
                ydl.report_warning(f'HLS manifest request failed with HTTP {error.status}')
                new_error = error.status
            except RequestError as error:
                ydl.report_warning(str(error))
                new_error = 502

            with lock:
                if new_manifest is not None:
                    manifest = new_manifest
                    manifest_error = None
                else:
                    manifest_error = new_error
            ready_event.set()
            if stop_event.wait(interval):
                break

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != '/index.m3u8':
                self.send_error(404)
                return

            with lock:
                data = manifest
                error = manifest_error
            if data is None:
                self.send_error(error or 502)
                return

            self.send_response(200)
            self.send_header('Content-Type', 'application/vnd.apple.mpegurl')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        start_daemon_thread(update_manifest)
        ready_event.wait()
        start_daemon_thread(server.serve_forever)
        try:
            yield f'http://127.0.0.1:{server.server_port}/index.m3u8'
        finally:
            stop_event.set()
            server.shutdown()


def _download_to_pipe(ydl, downloader, info, pipe):
    # Keep yt-dlp's native HTTP range requests and fragment handling without redirecting sys.stdout.
    class PipeDownloader(downloader):

        def sanitize_open(self, filename, mode):
            if filename == '-':
                return pipe, filename
            return super().sanitize_open(filename, mode)

        def _download_fragment(self, ctx, *args, **kwargs):
            # Keep yt-dlp's "-FragN" files out of the working directory.
            ctx['tmpfilename'] = os.path.join(directory, 'stream')
            try:
                return super()._download_fragment(ctx, *args, **kwargs)
            finally:
                ctx['tmpfilename'] = '-'

    temp_dir = tempfile.TemporaryDirectory() if downloader is DashSegmentsFD else nullcontext()
    with pipe, temp_dir as directory:
        try:
            PipeDownloader(ydl, ydl.params).download('-', info)
        except DownloadError:
            pass  # yt-dlp already logged the error.


@contextmanager
def _open_stream(ydl, info, interval):
    # For a combined format such as bestvideo+bestaudio, only the audio input is needed.
    if info.get('requested_formats'):
        formats = info['requested_formats']
        fmt = next((f for f in formats if f.get('acodec') != 'none'), formats[0])
        info = {**info, **fmt}
        del info['requested_formats']

    url = info['url']
    protocol = info['protocol']
    headers = info.get('http_headers') or {}
    downloader = get_suitable_downloader(info, ydl.params, to_stdout=True)
    cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error']
    output = ['-vn', '-f', 'f32le', '-ac', '1', '-ar', str(SAMPLE_RATE), 'pipe:1']
    if downloader in (HttpFD, DashSegmentsFD):
        with subprocess.Popen(cmd + ['-i', 'pipe:0'] + output, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            start_daemon_thread(_download_to_pipe, ydl, downloader, info, proc.stdin)
            yield proc
        return

    env = os.environ.copy()
    if proxy := ydl.params.get('proxy'):
        env['http_proxy'] = env['HTTP_PROXY'] = proxy
    relay = nullcontext(url)
    if protocol in ('m3u8', 'm3u8_native') and interval > 0:
        relay = _relay(ydl, url, headers, interval)
        env['no_proxy'] = '127.0.0.1,' + env.get('no_proxy', env.get('NO_PROXY', ''))
        env['NO_PROXY'] = env['no_proxy']
    if url.startswith(('http:', 'https:')):
        if headers:
            cmd += ['-headers', ''.join(f'{k}: {v}\r\n' for k, v in headers.items())]
        cookies = ydl.cookiejar.get_cookies_for_url(url)
        if cookies:
            cmd += ['-cookies', ''.join(f'{c.name}={c.value}; path={c.path}; domain={c.domain};\r\n' for c in cookies)]
    if protocol == 'http_dash_segments' and info.get('is_live'):
        cmd += ['-re']
    if protocol == 'http_dash_segments' and 'manifest_stream_number' in info:
        output = ['-map', f"0:{info['manifest_stream_number']}"] + output
    with relay as source, subprocess.Popen(cmd + ['-i', source] + output, stdout=subprocess.PIPE, env=env) as proc:
        yield proc


def run_yt_dlp(url, cookies, proxy, *, format=None, read_audio=None, manifest_proxy_interval=0):

    class AudioPP(PostProcessor):

        def run(self, info):
            with _open_stream(self._downloader, info, manifest_proxy_interval) as process:
                read_audio(process)
            return [], info

    options = {'cookiefile': cookies or None, 'proxy': proxy or None}
    if read_audio is None:
        options['listformats'] = True
    else:
        options.update({
            'format': format,
            'skip_download': True,
            'outtmpl': '-',
            'quiet': True,
            'noprogress': True,
            'retries': 10,
            'fragment_retries': 10,
        })

    try:
        with YoutubeDL(options) as ydl:
            if read_audio:
                ydl.add_post_processor(AudioPP(), when='before_dl')
            return ydl.download([url])
    except DownloadError:
        return 1
    except KeyboardInterrupt:
        return 130
