"""Gateway security: input validation, stored-XSS, SSRF, size limits (Phase 1)."""
import io
import zipfile

from conftest import upload


def test_valid_jpeg_is_accepted_and_queued(client, jpeg_bytes):
    r = upload(client, jpeg_bytes)
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "processing"
    assert body["job"]["state"] == "queued"


def test_zip_renamed_to_jpg_is_rejected(client):
    buf = io.BytesIO()
    zipfile.ZipFile(buf, "w").writestr("payload.txt", "x" * 500)
    r = upload(client, buf.getvalue(), name="photo.jpg")
    assert r.status_code == 422
    assert "do not match any supported media format" in r.json()["detail"]


def test_video_submitted_as_image_names_the_real_type(client):
    mp4 = (__import__("conftest").MEDIA / "video.mp4").read_bytes()[:4096]
    r = upload(client, mp4, name="clip.jpg")
    assert r.status_code == 422
    assert "MP4 video" in r.json()["detail"]


def test_bug2_stored_extension_comes_from_bytes_not_filename(client, jpeg_bytes):
    """BUG #2: an image uploaded as x.html was stored and served as text/html."""
    r = upload(client, jpeg_bytes, name="x.html")
    assert r.status_code == 201
    url = r.json()["fileUrl"]
    assert url.endswith(".jpg"), url
    served = client.get("/uploads/" + url.split("/uploads/")[1])
    assert served.status_code == 200
    assert served.headers["content-type"].startswith("image/jpeg")


def test_bug2_evidence_is_served_with_protective_headers(client, jpeg_bytes):
    url = upload(client, jpeg_bytes).json()["fileUrl"]
    served = client.get("/uploads/" + url.split("/uploads/")[1])
    assert served.headers["x-content-type-options"] == "nosniff"
    assert "sandbox" in served.headers["content-security-policy"]


def test_nosniff_on_api_responses(client):
    assert client.get("/api/health").headers["x-content-type-options"] == "nosniff"


def test_oversized_upload_is_refused_with_413(client, jpeg_bytes):
    """MAX_FILE_SIZE_MB is 1 in the test environment."""
    big = jpeg_bytes + b"\0" * (1024 * 1024)
    r = upload(client, big)
    assert r.status_code == 413


def test_wrong_declared_content_type_is_refused(client, jpeg_bytes):
    r = upload(client, jpeg_bytes, ctype="application/x-msdownload")
    assert r.status_code == 422


def test_unknown_media_type_is_refused(client, jpeg_bytes):
    r = upload(client, jpeg_bytes, media_type="pdf")
    assert r.status_code == 400


def test_file_and_url_together_are_refused(client, jpeg_bytes):
    r = upload(client, jpeg_bytes, media_url="https://example.com/a.jpg")
    assert r.status_code == 400


def test_title_longer_than_200_is_refused(client, jpeg_bytes):
    """BUG #8: a 5,000-character title used to be accepted."""
    assert upload(client, jpeg_bytes, title="A" * 5000).status_code == 422
    assert upload(client, jpeg_bytes, title="   ").status_code == 422
    assert upload(client, jpeg_bytes, title="A" * 200).status_code == 201


def _submit_url(client, url):
    return client.post("/api/cases", data={"title": "u", "media_type": "image",
                                           "media_url": url})


def test_ssrf_loopback_private_and_metadata_addresses_are_refused(client):
    for url in ("http://127.0.0.1:8000/a.jpg", "http://localhost/a.jpg",
                "http://10.0.0.5/a.jpg", "http://192.168.1.1/a.jpg",
                "http://169.254.169.254/latest/meta-data/"):
        r = _submit_url(client, url)
        assert r.status_code == 400, url


def test_ssrf_non_http_schemes_are_refused(client):
    for url in ("file:///etc/passwd", "ftp://example.com/a.jpg", "gopher://x/"):
        assert _submit_url(client, url).status_code == 400, url
