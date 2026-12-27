"""Open the live demo in a real browser, wake it if it is asleep, and check that it works.

A plain HTTP request is not enough: Streamlit answers 200 even while the app is asleep.
"""
import time

from playwright.sync_api import sync_playwright

URL = "https://introba-fraud-detection.streamlit.app"
READY_TEXT = "Scoring API online"
WAKE_BUTTON = "get this app back up"
ATTEMPTS = 3
WAIT_SECONDS = 300


def visit(page) -> bool:
    start = time.time()
    page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
    while time.time() - start < WAIT_SECONDS:
        wake = page.get_by_role("button", name=WAKE_BUTTON)
        if wake.count():
            print("The demo was asleep, waking it up")
            wake.first.click()
            page.wait_for_timeout(5_000)
        # Streamlit Cloud shows the app inside an iframe, so look in every frame.
        if any(frame.get_by_text(READY_TEXT).count() for frame in page.frames):
            print(f"The demo works, ready after {time.time() - start:.0f} s")
            page.wait_for_timeout(10_000)
            return True
        page.wait_for_timeout(2_000)
    print(f"The demo was not ready after {WAIT_SECONDS} s")
    return False


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for attempt in range(1, ATTEMPTS + 1):
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            try:
                ready = visit(page)
            except Exception as exc:  # noqa: BLE001 - a network error is worth another attempt
                print(f"Attempt {attempt} failed: {exc}")
                ready = False
            try:
                page.screenshot(path="demo.png")
            except Exception as exc:  # noqa: BLE001 - the picture is only for reading the log later
                print(f"No screenshot: {exc}")
            page.close()
            if ready:
                return
        raise SystemExit("The live demo is down")


if __name__ == "__main__":
    main()
