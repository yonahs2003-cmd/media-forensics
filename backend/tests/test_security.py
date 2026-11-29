import urllib.request
import urllib.error
import socket
import sys
import os
import pytest

API_BASE = "http://127.0.0.1:8000"


def _server_is_running():
    """Check if the backend server is reachable."""
    try:
        s = socket.create_connection(("127.0.0.1", 8000), timeout=1)
        s.close()
        return True
    except (ConnectionRefusedError, OSError):
        return False


requires_server = pytest.mark.skipif(
    not _server_is_running(),
    reason="Backend server is not running at http://127.0.0.1:8000"
)


@requires_server
def test_get_path_traversal():
    print("Testing GET case validation...")
    try:
        urllib.request.urlopen(f"{API_BASE}/cases/my.case")
        pytest.fail("Request succeeded but should have failed!")
    except urllib.error.HTTPError as e:
        assert e.code == 400, f"Received HTTP {e.code} instead of 400."
        print("  PASS: Received 400 Bad Request.")


@requires_server
def test_delete_path_traversal():
    print("Testing DELETE case validation...")
    req = urllib.request.Request(f"{API_BASE}/cases/my.case", method="DELETE")
    try:
        urllib.request.urlopen(req)
        pytest.fail("Request succeeded but should have failed!")
    except urllib.error.HTTPError as e:
        assert e.code == 400, f"Received HTTP {e.code} instead of 400."
        print("  PASS: Received 400 Bad Request.")


@requires_server
def test_post_path_traversal():
    print("Testing POST path traversal in case_id...")
    # Multipart request helper
    boundary = "Boundary-SecurityTest"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="test.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
        f"fake file content\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    
    req = urllib.request.Request(
        f"{API_BASE}/analyze/image?case_id=../../bad",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    try:
        urllib.request.urlopen(req)
        pytest.fail("Request succeeded but should have failed!")
    except urllib.error.HTTPError as e:
        assert e.code == 400, f"Received HTTP {e.code} instead of 400."
        print("  PASS: Received 400 Bad Request.")


@requires_server
def test_upload_large_file():
    print("Testing POST large file upload...")
    # Send a payload larger than 25MB (e.g. 26MB)
    boundary = "Boundary-SecurityTest"
    file_content = b"a" * (26 * 1024 * 1024)
    body_header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="large.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8")
    body_footer = f"\r\n--{boundary}--\r\n".encode("utf-8")
    
    # Concatenate streaming chunks to save memory during construction
    body = body_header + file_content + body_footer
    
    req = urllib.request.Request(
        f"{API_BASE}/analyze/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    try:
        urllib.request.urlopen(req)
        pytest.fail("Upload of >25MB succeeded but should have failed!")
    except urllib.error.HTTPError as e:
        assert e.code == 400, f"Received HTTP {e.code} instead of 400."
        print("  PASS: Received 400 Bad Request (File too large).")




@requires_server
def test_upload_decompress_bomb():
    print("Testing POST image decompression bomb...")
    from PIL import Image
    import io
    # Create a 5000x5000 blank PNG (will compile to ~14KB)
    img = Image.new("RGB", (5000, 5000), color="white")
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    file_content = img_buf.getvalue()
    
    boundary = "Boundary-SecurityTest"
    body_header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="bomb.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8")
    body_footer = f"\r\n--{boundary}--\r\n".encode("utf-8")
    
    body = body_header + file_content + body_footer
    
    req = urllib.request.Request(
        f"{API_BASE}/analyze/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    try:
        urllib.request.urlopen(req)
        pytest.fail("Upload of 5000x5000 image succeeded but should have failed!")
    except urllib.error.HTTPError as e:
        assert e.code == 400, f"Received HTTP {e.code} instead of 400."
        assert "dimensions" in e.read().decode("utf-8").lower()
        print("  PASS: Received 400 Bad Request (Image dimensions exceed max permitted).")
@requires_server
def test_get_case_by_sha256():
    print("Testing GET case by SHA-256...")
    import json
    try:
        # 1. Fetch list of cases to find a valid hash
        res = urllib.request.urlopen(f"{API_BASE}/cases")
        cases = json.loads(res.read().decode("utf-8"))
        if not cases:
            # If no cases exist, upload a small one first
            boundary = "Boundary-SecurityTest"
            body = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="test.png"\r\n'
                f"Content-Type: image/png\r\n\r\n"
                # a valid 1x1 PNG pixel representation
                f"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x60\x60\x00\x00\x00\x02\x00\x01\xe2\x21\xbc\x33\x00\x00\x00\x00IEND\xaeB`\x82"
                f"\r\n--{boundary}--\r\n"
            ).encode("latin1")
            
            req = urllib.request.Request(
                f"{API_BASE}/analyze/image",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
            )
            urllib.request.urlopen(req)
            # Re-fetch cases
            res = urllib.request.urlopen(f"{API_BASE}/cases")
            cases = json.loads(res.read().decode("utf-8"))
            
        assert len(cases) > 0, "No cases found/created to test hash lookup."
        
        # 2. Get full details of the first case to find its SHA-256 hash
        cid = cases[0]["id"]
        res_detail = urllib.request.urlopen(f"{API_BASE}/cases/{cid}")
        case_data = json.loads(res_detail.read().decode("utf-8"))
        
        file_info = [e for e in case_data["evidence"] if e["finding"] == "file_info"][0]
        sha256 = file_info["details"]["sha256"]
        
        # 3. Query the endpoint using the hash
        res_hash = urllib.request.urlopen(f"{API_BASE}/cases/sha256/{sha256}")
        report_by_hash = json.loads(res_hash.read().decode("utf-8"))
        
        assert report_by_hash["verdict"] == case_data["verdict"]
        print("  PASS: Successfully retrieved case report by SHA-256 hash.")
        
    except Exception as e:
        pytest.fail(f"Failed to query case by hash: {e}")


@requires_server
def test_security_headers():
    print("Testing security headers...")
    try:
        res = urllib.request.urlopen(f"{API_BASE}/health")
        headers = res.info()
        assert headers.get("X-Frame-Options") == "DENY"
        assert headers.get("X-Content-Type-Options") == "nosniff"
        assert headers.get("X-XSS-Protection") == "1; mode=block"
        assert headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert "Content-Security-Policy" in headers
        print("  PASS: Security headers present and correct.")
    except Exception as e:
        pytest.fail(f"Failed security headers verification: {e}")


@requires_server
def test_case_id_length_limit():
    print("Testing Case ID length limit...")
    long_id = "a" * 65
    boundary = "Boundary-SecurityTest"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="test.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
        f"fake file content\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    
    req = urllib.request.Request(
        f"{API_BASE}/analyze/image?case_id={long_id}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    try:
        urllib.request.urlopen(req)
        pytest.fail("Upload with case ID > 64 chars succeeded but should have failed!")
    except urllib.error.HTTPError as e:
        assert e.code == 400, f"Received HTTP {e.code} instead of 400."
        assert "too long" in e.read().decode("utf-8").lower()
        print("  PASS: Received 400 Bad Request for long case ID.")


def test_rate_limiter_logic():
    print("Testing RateLimiter class logic...")
    from main import RateLimiter
    limiter = RateLimiter(requests_per_minute=3)
    assert limiter.is_allowed("1.2.3.4") is True
    assert limiter.is_allowed("1.2.3.4") is True
    assert limiter.is_allowed("1.2.3.4") is True
    assert limiter.is_allowed("1.2.3.4") is False
    assert limiter.is_allowed("5.6.7.8") is True
    print("  PASS: RateLimiter unit logic verified.")


def main():
    """Standalone runner — requires the server to be running."""
    if not _server_is_running():
        print("ERROR: Backend server is not running at http://127.0.0.1:8000")
        print("Start it with: uvicorn main:app --reload")
        sys.exit(1)

    print("Running Security Integration Tests...")
    tests = [
        test_get_path_traversal,
        test_delete_path_traversal,
        test_post_path_traversal,
        test_upload_large_file,
        test_upload_decompress_bomb,
        test_get_case_by_sha256,
        test_security_headers,
        test_case_id_length_limit,
        test_rate_limiter_logic
    ]
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
    
    print(f"\nPassed: {passed}/{len(tests)}")
    if passed == len(tests):
        print("All security tests passed!")
        sys.exit(0)
    else:
        print("Some security tests failed.")
        sys.exit(1)

if __name__ == "__main__":
    main()
