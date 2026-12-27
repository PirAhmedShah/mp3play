/* mp3play Chrome extension — MV3 service worker (daemon-free Native Messaging bridge) */

const NATIVE_HOST_NAME = "com.mp3play.host";

function sendNative(payload) {
  return new Promise((resolve) => {
    try {
      chrome.runtime.sendNativeMessage(NATIVE_HOST_NAME, payload, (response) => {
        const lastErr = chrome.runtime.lastError;
        if (lastErr) {
          const msg = lastErr.message || "Native Messaging error";
          const hostMissing =
            /not found|specified native messaging host|forbidden/i.test(msg);
          resolve({
            ok: false,
            hostMissing,
            error: hostMissing
              ? "mp3play Native Messaging host is not installed. Run ./chrome-extension/install-native-host.sh"
              : msg,
          });
          return;
        }
        if (!response || typeof response !== "object") {
          resolve({
            ok: false,
            error: "Empty response from mp3play Native Messaging host.",
          });
          return;
        }
        resolve(response);
      });
    } catch (err) {
      resolve({
        ok: false,
        error: err && err.message ? err.message : String(err),
      });
    }
  });
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || typeof message !== "object") return false;

  if (message.type === "mp3play_ping_host") {
    sendNative({ action: "ping" }).then(sendResponse);
    return true;
  }

  if (message.type === "mp3play_send_native") {
    const payload = Object.assign({ action: "import_playlist" }, message.payload || {});
    sendNative(payload).then(sendResponse);
    return true;
  }

  return false;
});
