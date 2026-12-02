# Private Asterisk / Linphone integration

## Status and scope

The former Asterisk stubs now have an opt-in implementation:

- [Media transport](../app/services/telephony_asterisk.py): native binary ulaw,
  strict JSON `MEDIA_START`, 160-byte/20 ms output framing, silence padding,
  `MEDIA_XOFF`/`MEDIA_XON`, `FLUSH_MEDIA`, correlated `MARK_MEDIA` completion.
- [ARI controller](../app/services/asterisk_ari.py): authenticated event subscription,
  caller admission, answer, owned mixing bridge and ExternalMedia channel,
  isolated dialplan transfers, disconnect/partial-setup cleanup and deadlines.
- [Session adapter](../app/services/asterisk_session.py): reuses the existing
  STT → LLM/RAG → TTS pipeline without Twilio envelopes or call-control fallback.
  The opener explicitly identifies a non-production test assistant.

This is **implemented and locally protocol-tested, not live-PBX-certified**.
No Asterisk package/image, cloud host, SIP registration, audible call quality,
TLS reverse proxy or hardware/model fit is certified by those tests. Twilio
security gaps are unchanged and are not bypassed by selecting Asterisk.

Use a pinned supported **Asterisk 22 LTS patch release >=22.8.0**. Required
modules include `chan_websocket`, `res_websocket_client`, `res_http_websocket`,
`res_ari` and ARI channel/bridge/event/application resources, `app_stasis`,
`app_dial`, PJSIP channel/registrar/auth modules, `bridge_simple`, `bridge_softmix`,
`func_groupcount` and the ulaw codec. Verify the installed build; old packages
may lack them.

Only JSON controls (`f(json)`) with ulaw/8000 Hz are supported. Legacy text
controls, RTP ExternalMedia, slin/Opus, arbitrary PSTN/SIP routing, attended
transfer and post-transfer AI reopen are intentionally unsupported.

## 1. Topology and trust boundary

Run the app and PBX as same-host services for the initial test:

1. Authenticated Linphone endpoint 1000 dials private extension 7000.
2. The dialplan enters `Stasis(therfour,inbound)` with a 300-second absolute limit.
3. Therfour's separate ARI event connection admits exactly one call from the
   configured PJSIP endpoint name, answers it and creates a mixing bridge.
4. ARI creates `channels/externalMedia` with `transport=websocket`,
   `encapsulation=none`, `format=ulaw`, `transport_data=f(json)` and the configured
   `websocket_client.conf` connection name. Both channels are added to the bridge.
5. Asterisk connects to the private HTTPS/WSS reverse proxy using HTTP Basic
   authentication. The app binds `MEDIA_START.channel_id` to its **owned media
   channel**, not the caller ID or a caller-provided query parameter. A duplicate
   or unknown channel is rejected before inference.
6. Audio flows through the normal turn pipeline. On interruption the active
   turn is cancelled/joined, then `FLUSH_MEDIA` clears queued PBX playback.

Run **exactly one Uvicorn worker and one replica**, without reload. The ARI
registry, one-call cap and model state are process-local. Do not start a second
process subscribed to the same Stasis app. This integration does not implement
the shared benchmark/call lock or EC2 lifetime/monthly budget controller.

The media password protects the PBX-to-app socket; ARI uses a **different**
credential. Both carry call-control authority. Keep ARI loopback-only, or place
it on private HTTPS with a valid certificate; remote plaintext ARI is rejected.
Disable HTTP client environment proxies for ARI REST. Media credentials must be
at least 32 characters and remain secret; they are not URL query parameters.

The app must be behind a private route allowlist. Do not accidentally expose
the existing unsigned Twilio routes or DEBUG-enabled harnesses via the same
listener. Use TLS and VPN/firewall restrictions; these app settings do not
configure a reverse proxy or open firewall ports.

## 2. PBX configuration and credentials

Review/copy the private examples into a dedicated test PBX, **not over an
existing production/FreePBX configuration**:

- [extensions.conf](../config/asterisk/extensions.conf): 7000 → Stasis; optional
  7001 → controlled PJSIP/1001 helper. No outbound includes or trunks.
- [websocket_client.conf](../config/asterisk/websocket_client.conf): per-call
  WSS media client, subprotocol `media`, certificate verification enabled.
- [ari.conf](../config/asterisk/ari.conf) and [http.conf](../config/asterisk/http.conf):
  authenticated writable ARI user bound to loopback.
- [pjsip.conf](../config/asterisk/pjsip.conf): two individually authenticated
  loopback ulaw peers, no anonymous endpoint or SIP REFER transfer.
- [rtp.conf](../config/asterisk/rtp.conf): bounded test RTP range 10000–10019.

Replace every password placeholder with independently generated random secrets.
Change `therfour.test` to a name with a certificate trusted by Asterisk. Keep
populated files mode 0600 under the service account and out of Git/logs.
For remote clients, bind SIP to a specific VPN interface and firewall both
SIP and the bounded RTP range to approved peers. Loopback examples cannot be
used from a different host without explicit networking/TLS configuration.

Do not disable certificate/hostname checks to get a connection working. Add a
private CA trust file when appropriate. For FreePBX, use its supported custom
include mechanism and review the resulting routing graph; GUI ownership does
not create the media adapter automatically.

## 3. Application settings and start

Application settings are listed in [.env.example](../.env.example). Set in a
protected service environment:

| Setting | Initial private test value |
| --- | --- |
| `ASTERISK_ENABLED` | `true` (defaults to `false`) |
| `ASTERISK_ARI_URL` | `http://127.0.0.1:8088/ari` for same-host services |
| `ASTERISK_ARI_USERNAME` / `ASTERISK_ARI_PASSWORD` | Dedicated writable ARI user/secret |
| `ASTERISK_ARI_APP` | `therfour`, matching `Stasis(...)` |
| `ASTERISK_MEDIA_CONNECTION` | `therfour-media`, matching the PBX client section |
| `ASTERISK_MEDIA_USERNAME` / `ASTERISK_MEDIA_PASSWORD` | Match PBX media client credentials |
| `ASTERISK_ALLOWED_ENDPOINTS` | `1000` (exact authenticated PJSIP endpoint name) |
| `ASTERISK_TRANSFER_TARGETS` | `{}` until the helper route is explicitly approved |
| `ASTERISK_TRANSFER_CONTEXT` | `therfour-transfer`, with no trunk includes |
| `ASTERISK_CALL_TIMEOUT_S` | `300`, upper bound enforced in settings |
| `ASTERISK_MEDIA_TIMEOUT_S` | `10`, handshake deadline |
| `ASTERISK_FLOW_TIMEOUT_S` | `30`, send/backpressure/playback wait limit |
| `ASTERISK_MAX_FRAME_BYTES` | `6400`, app-level inbound media/control limit |

Keep `DEBUG`, both harness flags and all post-transfer reopen/stay-on-line
settings disabled. Controller startup rejects reopen settings it cannot honor.
Use tested local model files and a model configuration known to fit the machine.

After the PBX and private TLS proxy are configured, start the app as one worker
using `uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
--ws-max-size 65500 --ws-max-queue 16`. These WebSocket server bounds complement
the application-level limit (which applies after receiving a frame). The existing
Docker image may be used with an equivalent explicit command, private networks
and correct ARI address/TLS routing, but no PBX Compose deployment is supplied.
Loopback inside an app container is **not the host PBX**.

Do **not** combine credentialed Asterisk operation with the synthetic
[sandbox overlay](../docker-compose.sandbox.yml): it intentionally forces
`ASTERISK_ENABLED=false` and clears credentials. There is no automatic cloud
provisioning or PBX installation in this feature.

The app reconnects ARI events after failure, cleaning up owned calls first.
New media requires an active event connection. `/health` remains liveness,
not an ARI/model-readiness assertion. Check PBX modules, the registered Stasis
application and real inference readiness before admitting testers.

## 4. Transfers, hangup and cleanup

All targets are denied unless they have an **exact** entry in
`ASTERISK_TRANSFER_TARGETS`. For example, after approving the helper route,
the JSON environment value `{"sip:1001@pbx.test":"7001"}` maps the model's
`TRANSFER:sip:sip:1001@pbx.test` directive target to private extension 7001.
The target must match exactly, including its `sip:` scheme; the directive parser
does not add that scheme automatically. This map is separate from the legacy
Twilio E.164/domain allowlists and bypass behavior.

The adapter rejects `911`/`988` even when explicitly mapped and rejects those
extensions as mapping destinations. It does not construct a PJSIP/trunk endpoint
from model text. Configuration authors must ensure no mapped private extension
can dial emergency/PSTN services indirectly. Never test a real emergency call.

After verbal confirmation, an allowed transfer plays the announcement, waits
for its playback mark, then continues the **caller** to the isolated dialplan
context through ARI. The separate media channel and bridge are deleted without
deleting the transferred caller. No audio monitoring or reopen is promised.
Post-transfer duration is bounded by the PBX absolute timeout, not the released
application session. The example dialplan also uses a channel `GROUP`/`GROUP_COUNT`
limit, retained across transfer until hangup, so a second caller cannot bypass
the call cap after the AI session is released. Preserve that guard if customizing
the dialplan. The helper cannot initiate another AI call unless separately
admitted in `ASTERISK_ALLOWED_ENDPOINTS` (and the PBX call cap permits it).

Caller hangup, media disconnect, event connection failure, missing media,
session deadline, setup failure and app shutdown clean up owned caller/media/
bridge resources. HTTP 404 is idempotent success; authentication/state/server
errors are not silently accepted. If cleanup is incomplete, the registry keeps
admission closed; inspect PBX resources and credentials, then restore/restart
the service deliberately. An ARI `ApplicationReplaced` event closes owned calls
and stops reconnecting, avoiding an ownership fight with a duplicate worker;
remove the duplicate before restart. It never deletes unrelated PBX calls.

Application shutdown cancels/joins async turn tasks and drops queued input.
Cancellation cannot forcibly kill a native model inference already running in
a worker thread; that limitation remains part of model resource planning.

## 5. Validation and remaining acceptance

[Asterisk tests](../tests/test_asterisk.py) exercise native binary/JSON framing,
invalid controls/codec/size, XOFF/XON and flush, correlated playback, Basic auth,
channel binding, authenticated route exchange, caller/bridge ownership,
single-call admission, transfer rejection, StasisEnd/transfer ordering,
partial-setup rollback, concurrent cleanup, deadlines and shared inference calls
with mocked STT/LLM/TTS. They require no PBX, GPU, container or provider account.

Before claiming real telephony acceptance in #17, register Linphone caller and
helper, dial 7000, hear two harmless response turns, interrupt playback, transfer
only to the controlled helper, end each leg and inspect PBX channels/bridges.
Also test a second caller, invalid auth, oversized frames, PBX/app disconnect,
backend failure, five-minute expiry and a restarted model service. Verify
emergency/unmapped routing only with local/mocked rejection, never live dialing.
Capture redacted outcomes, backend/device observations and actual latency; do
not infer live quality or an SLO from the protocol suite.

The shared pipeline still logs transcript/reply content. Use **synthetic test
speech only**, restricted access and no raw-content exports until retention/
redaction work is implemented. No real user recording/privacy certification is
provided here. See the [sandbox runbook](telephony-sandbox-runbook.md) for the
remaining deployment, evidence, benchmark isolation and rollback gates.

## Official protocol references

- [chan_websocket media, controls and version requirements](https://docs.asterisk.org/Configuration/Channel-Drivers/WebSocket/)
- [ARI channels, ExternalMedia and continue-in-dialplan](https://docs.asterisk.org/Latest_API/API_Documentation/Asterisk_REST_Interface/Channels_REST_API/)
- [WebSocket client configuration](https://docs.asterisk.org/Latest_API/API_Documentation/Module_Configuration/res_websocket_client/)
