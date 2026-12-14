"""Offline HTTP contract checks on the loopback-only FB27 Docker API."""

from http.client import HTTPConnection
import json


def check():
    conn = HTTPConnection("127.0.0.1", 8087, timeout=15)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        health = json.loads(response.read())
        if response.status != 200 or health != {
            "status": "ready",
            "models": ["SD7DB", "W5N"],
            "research_only": True,
        }:
            raise RuntimeError("Unexpected FB27 health response")
        for filename, manifest, status in (
            ("test.txt", "{}", 400),
            ("test.h5", "{}", 422),
            (
                "test.h5",
                '{"patient_id":"sample","biopsy_side":"LEFT",'
                '"scan_ids":["a","b","c","d"]}',
                422,
            ),
        ):
            body = (
                "--fb27\r\n"
                f'Content-Disposition: form-data; name="input_h5"; filename="{filename}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\nnot an H5\r\n"
                "--fb27\r\n"
                'Content-Disposition: form-data; name="request_json"\r\n\r\n'
                f"{manifest}\r\n--fb27--\r\n"
            )
            conn.request(
                "POST",
                "/predict",
                body,
                {"Content-Type": "multipart/form-data; boundary=fb27"},
            )
            response = conn.getresponse()
            raw = response.read()
            if response.status != status or b"sample" in raw:
                raise RuntimeError("Unexpected invalid-exam response")
    finally:
        conn.close()
    print("SD7DB and W5N ready. Invalid requests rejected. No exam scored.")


if __name__ == "__main__":
    check()
