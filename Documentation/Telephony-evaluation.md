# Telephony selection for Therfour

Assessment: 2026-11-30. Scope: one shared GPU sandbox, $50/month, 20 runtime
hours/month. This is a code-based recommendation, not approval to buy a number,
provision a PBX, or expose an endpoint. Original discovery material is retained in
[Open-source telephony options](Open-source_telephony_options.md).

## Recommendation

1. **Fastest real-call E2E: Twilio Programmable Voice + bidirectional Media
   Streams.** Not open-source, but it matches the implemented wire format and
   call-control path. Use a dedicated test subaccount/number with separately
   approved spending. Security hardening is still required before exposure.
2. **Best open-source path: Asterisk + Linphone**, initially private SIP only,
   without PSTN trunks or emergency routing. Linphone is a test SIP client, not
  the server or AI audio adapter. The opt-in [adapter](Asterisk.md) is now
  implemented and protocol-tested; live PBX/SIP validation is still required.
  No DID is needed for private SIP-to-SIP testing;
   real phone-network access still requires a carrier/trunk and associated costs.
3. Use existing synthetic Twilio-format audio validation immediately for
   inference regression. It is neither a Twilio network call nor a SIP call and
   cannot satisfy #17's real telephony acceptance criterion.

## Options against the actual code

| Option | Current fit | Additional work / verdict |
| --- | --- | --- |
| Twilio Media Streams | Implemented JSON/base64 mono mu-law 8 kHz, TwiML, REST transfer/hangup | Least integration work; add signatures, admission control, safe routing and live evidence |
| Asterisk | Opt-in native binary media/JSON controls and ARI lifecycle implemented; no live PBX evidence | Best self-hosted engine candidate; configure private PBX/TLS/peers and prove real call acceptance |
| FreePBX / MikoPBX | Can manage Asterisk; no automated GUI provisioning | Management layers, not a media adapter; defer GUI/admin surface for a one-call developer sandbox |
| FreeSWITCH | No adapter or deployment integration | Capable alternative when team expertise justifies it; ESL control alone is not a bidirectional AI media bridge |
| Linphone | No server adapter | Good caller/transfer-destination client with Asterisk, not a replacement for PBX/Media Streams |
| Fonoster | No adapter or pinned deployment in this repository | Broader platform integration rather than a drop-in; evaluate release/support/security and resource cost before adoption |
| VICIdial | No integration | Contact-center/dialer scope exceeds this single-agent sandbox; not recommended here |

Do not treat open-source software as free hosting or free PSTN service. Compare
carrier minutes, DID rental, media-stream charges, PBX memory/CPU, operations,
licensing for redistributed components, and engineering time before switching.
No current provider price quote or maintenance audit was performed for this table.

## Verified implementation and safety gaps

- [Call routes](../app/api/routes/calls.py): `POST /calls/inbound`, WebSocket
  `/calls/stream`, `POST /calls/transfer-completed` are Twilio paths. The Asterisk
  stream now requires Basic authentication and an ARI-owned media channel;
  successful HTTP/WebSocket routing alone is **not** live audio/call acceptance.
- [CallSession](../app/services/telephony.py): receives Twilio events, unwraps
  base64 audio, and sends JSON `media`, `mark`, and `clear`. In-process state and
  several call-control operations remain Twilio-coupled. A transport discriminator
  does not make the entire session provider-neutral.
- [Native Asterisk media](../app/services/telephony_asterisk.py),
  [ARI control](../app/services/asterisk_ari.py) and the
  [session adapter](../app/services/asterisk_session.py) replace the former stubs.
  The generator now emits valid `Stasis(...)` dialplan; ExternalMedia is created
  through ARI, not a fictional dialplan application. See [setup](Asterisk.md).
- Twilio signatures, account/caller admission, rate limits and an active-call cap
  are absent from the inspected routes. TLS alone is insufficient. Reconstruct
  the exact externally signed URL using configured origin and trusted proxy
  boundaries, not arbitrary `Host`/forwarded headers.
- **Emergency-target bypass:** `_validate_transfer_target()` returns early for
  `911`/`988`. Empty custom allowlists, disabled transfer catalog, and caller
  confirmation do **not** prohibit those calls. Before any credentialed sandbox
  Twilio call, add an application-enforced sandbox policy denying emergency/
  arbitrary destinations and test all mutation paths, including the live transfer
  harness. Asterisk's separate exact-map policy denies emergency/unmapped targets;
  it does not fix those Twilio mutation paths.
- `DEBUG=true` enables harness access even when harness flags are false. Keep it
  false. Authentication and caller consent do not replace outbound routing policy.
- The private [sandbox Compose profile](../docker-compose.sandbox.yml) clears
  provider credentials, disables harnesses and binds only loopback. It is for
  synthetic validation, **not** a credentialed public Twilio service.
- Voice audio crosses the telephony provider even when model inference is local.
  Do not repeat the README's broad "no data ever leaves" claim as a privacy guarantee.

## Asterisk implementation contract

Prefer a pinned, supported Asterisk 22 LTS patch release at least **22.8.0** if
using the documented JSON media-control format. Verify the selected package has
`chan_websocket`/WebSocket-client modules; deployment packaging is not verified.

The upstream driver was introduced in 20.16.0 / 21.11.0 / 22.6.0 / 23.0.0;
JSON control is documented from 20.18.0 / 22.8.0 / 23.2.0. Do not infer this
capability from an unpinned legacy Asterisk image or the original RTP-only ARI guide.

- Use `chan_websocket` with explicit `ulaw` format: binary mu-law audio (typically
  160 bytes per 20 ms) and separate TEXT control frames, not Twilio JSON media.
- Support `MEDIA_START`, disconnects and `MEDIA_XOFF`/`MEDIA_XON` backpressure;
  map `FLUSH_MEDIA` for interruption and `MARK_MEDIA`/completion events for
  playback tracking where supported. Older statements that there is no clear/mark
  equivalent are not true for this modern driver. Prove behavior with tests.
- Separate ARI event/control connections from the per-call media WebSocket.
  Create channels using supported `Dial(WebSocket/...)` configuration or the ARI
  external-media API (`transport=websocket`, `encapsulation=none`). Configure
  channel/bridge ownership, hangup cleanup and test-only transfer destinations.
- If using legacy RTP/UDP ExternalMedia instead, implement RTP framing, sequence,
  timing and NAT behavior explicitly; it is not raw binary WebSocket transport.
- Bind PBX management/ARI/media internally; expose SIP/RTP only to private VPN/test
  peers. Do not open generic SIP/RTP/ARI ports in the Twilio baseline security group.
- Prove two-way audio, interruption, hangup, allowed transfer, denied emergency
  routing and cleanup. Post-call reopen is a separate acceptance scenario, not an
  assumed Twilio callback equivalent.

## Sources and handoff

Official references consulted for this evaluation:

- [Twilio Media Streams overview and firewall/security requirements](https://www.twilio.com/docs/voice/media-streams)
- [Twilio wire messages and codec](https://www.twilio.com/docs/voice/media-streams/websocket-messages)
- [Asterisk chan_websocket versions, configuration and media controls](https://docs.asterisk.org/Configuration/Channel-Drivers/WebSocket/)
- [Original ARI ExternalMedia API and RTP behavior](https://docs.asterisk.org/Development/Reference-Information/Asterisk-Framework-and-API-Examples/External-Media-and-ARI/)
- [FreeSWITCH event socket control interface](https://developer.signalwire.com/freeswitch/FreeSWITCH-Explained/Modules/mod_event_socket_1048924/)
- [Linphone client role](https://www.linphone.org/en/linphone-softphone/)

Older [telephony contract notes](alignment_plan/telephony_contract_behavior.md)
are historical: the canonical turn types now exist in code, and modern Asterisk
supports media flush/mark controls. Do not use those notes as current implementation
or version evidence.

Infrastructure and E2E tasks: [shared topology](shared-runtime-topology.md) and
[sandbox runbook](telephony-sandbox-runbook.md), tracked in
[#16](https://github.com/argus1/Therfour/issues/16) and
[#17](https://github.com/argus1/Therfour/issues/17).
