// launcher_eval.mjs - evaluates JavaScript in the Android app's launcher page (a debuggable build) over the
// DevTools protocol, for testing its endpoints without tapping through the UI:
//   adb forward tcp:9223 localabstract:webview_devtools_remote_<pid of net.brawlonline.emissary>
//   node tools/android/launcher_eval.mjs [port] "<expression>"     (awaited; the result printed as JSON)
const [port, expression] = process.argv.length > 3 ? [process.argv[2], process.argv[3]] : ["9223", process.argv[2]];
const pages = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
const page = pages.find((p) => p.type === "page" && p.url.startsWith("https://launcher.emissary.android"));
if (!page) throw new Error("no launcher page: " + JSON.stringify(pages.map((p) => p.url)));
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((resolve, reject) => {
  ws.onopen = resolve;
  ws.onerror = reject;
});
ws.send(JSON.stringify({ id: 1, method: "Runtime.evaluate", params: { expression, awaitPromise: true, returnByValue: true } }));
const answer = await new Promise((resolve) => {
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.id === 1) resolve(msg);
  };
});
ws.close();
const r = answer.result;
if (r?.exceptionDetails) {
  console.error("exception:", r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails));
  process.exit(1);
}
console.log(JSON.stringify(r?.result?.value ?? r?.result, null, 2));
