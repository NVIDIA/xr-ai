// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { register } from 'node:module';
import test from 'node:test';

register('./web_camera_test_loader.mjs', import.meta.url);

const { LiveKitBackend } = await import(
  '../../client-samples/web/StreamKit/Backends/LiveKit/LiveKitBackend.js'
);
const { cameraPublishOptions } = await import(
  '../../client-samples/web/StreamKit/Backends/LiveKit/CameraOptions.js'
);
const { StreamSession } = await import(
  '../../client-samples/web/StreamKit/StreamSession.js'
);
const { CameraConfig, CameraEncodingConfig, LiveKitConfig } = await import(
  '../../client-samples/web/StreamKit/index.js'
);
const { INTERNAL_SEND_BYTE_STREAM } = await import(
  '../../client-samples/web/StreamKit/Backends/LiveKit/ByteStreamTransport.js'
);
const { ConnectionState } = await import(
  '../../client-samples/web/StreamKit/ConnectionState.js'
);
const {
  createBaseModel,
  connect: connectApp,
  loadConnectionDefaults,
  isSharedCloudXROrigin,
  cloudXRConnectionOptions,
  disconnect: disconnectApp,
  setCameraMode,
  startCamera: startAppCamera,
  wireBaseEvents,
  wireCertificateLink,
} = await import(
  '../../client-samples/web/App/core.js'
);

function makeMediaTrack(settings = { width: 1280, height: 720 }) {
  return {
    stopCount: 0,
    getSettings: () => ({ width: 1280, height: 720, facingMode: 'environment', ...settings }),
    stop() {
      this.stopCount += 1;
    },
  };
}

function makePublishedTrack(mediaTrack) {
  return {
    mediaStreamTrack: mediaTrack,
    stopCount: 0,
    stop() {
      this.stopCount += 1;
      mediaTrack.stop();
    },
  };
}

function makeRoom(publishTrack, {
  localTracks = [],
  remoteTracks = [],
  quality = 'unknown',
  streamBytes = null,
} = {}) {
  const handlers = new Map();
  const room = {
    options: { publishDefaults: { simulcast: true } },
    state: 'disconnected',
    streamedByteOptions: [],
    remoteParticipants: new Map(remoteTracks.length ? [[
      'remote',
      { trackPublications: new Map(remoteTracks.map((track, i) => [String(i), { track }])) },
    ]] : []),
    unpublishedTracks: [],
    startAudioCalls: 0,
    localParticipant: {
      connectionQuality: quality,
      trackPublications: new Map(localTracks.map((track, i) => [String(i), { track }])),
      publishTrack,
      publishData: async () => {},
      streamBytes: streamBytes ?? (async options => {
        room.streamedByteOptions.push(options);
        return {
          info: { id: 'stream-1' },
          write: async () => {},
          close: async () => {},
        };
      }),
      unpublishTrack: async track => {
        globalThis.__livekitRoom.unpublishedTracks.push(track);
      },
    },
    on(event, handler) {
      handlers.set(event, handler);
      return this;
    },
    emit(event, ...args) {
      handlers.get(event)?.(...args);
    },
    removeAllListeners() {
      handlers.clear();
    },
    async startAudio() {
      this.startAudioCalls += 1;
    },
    async connect() {
      this.state = 'connected';
    },
    async disconnect() {
      this.state = 'disconnected';
    },
  };
  return room;
}

async function connectedBackend(t, publishTrack, options = {}) {
  const room = makeRoom(publishTrack, options);
  globalThis.__livekitRoom = room;
  const backend = new LiveKitBackend({
    host: 'localhost',
    port: 7880,
    secure: false,
    token: 'test-token',
    tokenURL: null,
    hubIdentity: options.hubIdentity ?? null,
  });
  t.after(() => backend.disconnect());
  options.configure?.(backend);
  await backend.connect({ identity: 'browser-test' });
  return { backend, room };
}

test('the page fetches its token and connects to the exact configured LiveKit URL', async t => {
  const page = new URL('https://hub.example:8080/sample/index.html');
  const liveKitURL = 'wss://livekit.example:8443/team-a/signal';
  const tokenURL = 'https://issuer.example:9443/team-b/token?deployment=local';
  const requests = [];
  const originalWindow = globalThis.window;
  t.after(() => { globalThis.window = originalWindow; });
  globalThis.window = { location: page };

  t.mock.method(globalThis, 'fetch', async url => {
    requests.push(url.toString());
    if (requests.length === 1) {
      return Response.json({ liveKitURL, tokenURL, cloudXRPort: 8080 });
    }
    return Response.json({ token: 'test-token', url: 'wss://wrong.example' });
  });

  const model = createBaseModel();
  assert.deepEqual(await loadConnectionDefaults(model), { liveKitURL, tokenURL, cloudXRPort: 8080 });
  const room = makeRoom();
  const roomConnect = t.mock.method(room, 'connect');
  const oldRoom = globalThis.__livekitRoom;
  t.after(() => { globalThis.__livekitRoom = oldRoom; });
  globalThis.__livekitRoom = room;
  t.after(() => disconnectApp(model, () => {}));
  model.identity = 'browser-test';

  await connectApp(model, { render() {}, showError: assert.fail });
  assert.deepEqual(requests, [
    'https://hub.example:8080/sample/connection-config.json',
    tokenURL + '&identity=browser-test',
  ]);
  assert.deepEqual(roomConnect.mock.calls[0].arguments.slice(0, 2), [liveKitURL, 'test-token']);
});

test('partial defaults expand the page host and leave the other field empty', async t => {
  const previousWindow = globalThis.window;
  t.after(() => { globalThis.window = previousWindow; });
  globalThis.window = { location: new URL('https://[2001:db8::1]:8080/index.html') };
  const load = t.mock.method(globalThis, 'fetch', async () => {
    return Response.json({ tokenURL: 'https://{host}:7883/tenant/token' });
  });
  const model = createBaseModel();
  await loadConnectionDefaults(model);
  assert.equal(model.liveKitURL, '');
  assert.equal(model.tokenServerURL, 'https://[2001:db8::1]:7883/tenant/token');
  assert.equal(load.mock.calls.length, 1);
});

test('host templates substitute dollar characters literally', async t => {
  const oldWindow = globalThis.window;
  t.after(() => { globalThis.window = oldWindow; });
  globalThis.window = { location: new URL('https://demo$&.example/index.html') };
  t.mock.method(globalThis, 'fetch', async () => Response.json({
    liveKitURL: 'wss://{host}:7883',
    tokenURL: 'https://{host}:7883/token',
  }));
  const model = createBaseModel();
  await loadConnectionDefaults(model);
  assert.equal(model.liveKitURL, 'wss://demo$&.example:7883');
  assert.equal(model.tokenServerURL, 'https://demo$&.example:7883/token');
});

test('missing, non-JSON, or timed-out browser config leaves the form empty', async t => {
  const previousWindow = globalThis.window;
  t.after(() => { globalThis.window = previousWindow; });
  globalThis.window = { location: new URL('http://localhost:8080/index.html') };
  const signal = AbortSignal.abort();
  const timeout = t.mock.method(AbortSignal, 'timeout', () => signal);
  const model = createBaseModel();
  for (const behavior of [
    () => new Response(null, { status: 404 }),
    () => new Response('{"liveKitURL":"wss://wrong.example"}', { headers: { 'content-type': 'text/html' } }),
    (_url, { signal }) => { signal.throwIfAborted(); },
  ]) {
    const fetch = t.mock.method(globalThis, 'fetch', behavior);
    await loadConnectionDefaults(model);
    assert.equal(fetch.mock.calls[0].arguments[1].signal, signal);
    fetch.mock.restore();
    assert.equal(model.liveKitURL, '');
    assert.equal(model.tokenServerURL, '');
  }
  assert.deepEqual(timeout.mock.calls.map(call => call.arguments), [[3000], [3000], [3000]]);
});

test('Connect requires both fields or a pasted JWT', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', () => assert.fail('JWT must bypass the issuer'));
  const room = makeRoom();
  const roomConnect = t.mock.method(room, 'connect');
  const previousRoom = globalThis.__livekitRoom;
  t.after(() => { globalThis.__livekitRoom = previousRoom; });
  globalThis.__livekitRoom = room;
  const errors = [];
  const opts = { render() {}, showError: message => errors.push(message) };
  const model = createBaseModel();
  t.after(() => disconnectApp(model, opts.render));

  await connectApp(model, opts);
  model.liveKitURL = 'wss://livekit.example:7883';
  await connectApp(model, opts);
  assert.deepEqual(errors, ['Enter a LiveKit URL.', 'Enter a Token URL or paste a JWT.']);
  assert.equal(model.connectionState, ConnectionState.DISCONNECTED);

  model.token = 'pasted-jwt';
  model.tokenServerURL = 'https://unused.example/token';
  await connectApp(model, opts);
  assert.equal(fetch.mock.calls.length, 0);
  assert.deepEqual(roomConnect.mock.calls[0].arguments.slice(0, 2), [new URL(model.liveKitURL).href, 'pasted-jwt']);
});

test('Connect prefers an entered issuer and uses the configured default when blank', async t => {
  const oldWindow = globalThis.window;
  const oldRoom = globalThis.__livekitRoom;
  t.after(() => {
    globalThis.window = oldWindow;
    globalThis.__livekitRoom = oldRoom;
  });
  globalThis.window = { location: new URL('https://hub.example/nested/') };
  const fetch = t.mock.method(globalThis, 'fetch', async () => {
    throw new TypeError('failed to fetch');
  });
  const model = createBaseModel();
  model.liveKitURL = 'wss://livekit.example';
  model.identity = 'browser-test';
  model.defaultTokenURL = 'https://issuer.example/default?private=redacted';
  model.tokenServerURL = 'https://issuer.example/entered?private=redacted';
  const errors = [];
  const opts = { render() {}, showError: message => errors.push(message) };

  globalThis.__livekitRoom = makeRoom();
  await connectApp(model, opts);
  model.tokenServerURL = '';
  model.developmentCA = true;
  globalThis.__livekitRoom = makeRoom();
  await connectApp(model, opts);

  assert.deepEqual(fetch.mock.calls.map(call => new URL(call.arguments[0]).pathname), ['/entered', '/default']);
  assert.match(errors[0], /issuer.example\/entered.*CORS/);
  assert.doesNotMatch(errors[0], /redacted|\/cert/);
  assert.match(errors[1], /issuer.example\/default.*https:\/\/hub.example\/nested\/cert/);
  assert.doesNotMatch(errors[1], /redacted/);
});

test('secure browser pages allow loopback signaling and reject remote plaintext', async t => {
  const oldLocation = globalThis.location;
  const oldRoom = globalThis.__livekitRoom;
  t.after(() => {
    globalThis.location = oldLocation;
    globalThis.__livekitRoom = oldRoom;
  });
  globalThis.location = new URL('https://hub.example');
  globalThis.__livekitRoom = makeRoom();
  const roomConnect = t.mock.method(globalThis.__livekitRoom, 'connect');
  const model = createBaseModel();
  model.token = 'jwt';
  t.after(() => disconnectApp(model, () => {}));
  const errors = [];
  const opts = { render() {}, showError: message => errors.push(message) };
  model.liveKitURL = 'ws://remote.example:7880';
  await connectApp(model, opts);
  assert.match(errors[0], /Use a wss:\/\/ LiveKit URL/);
  model.liveKitURL = 'wss://remote.example:7883';
  model.token = '';
  model.tokenServerURL = 'http://issuer.example/token';
  await connectApp(model, opts);
  assert.match(errors[1], /Use an HTTPS Token URL/);
  for (const host of ['127.0.0.1', '127.2.3.4', 'client.localhost', '[::1]']) {
    model.liveKitURL = 'ws://' + host + ':7880';
    model.token = 'jwt';
    await connectApp(model, opts);
    assert.deepEqual(roomConnect.mock.calls.at(-1).arguments.slice(0, 2), [new URL(model.liveKitURL).href, 'jwt']);
    await disconnectApp(model, opts.render);
  }
});

test('LiveKit certificate link follows the development signaling origin and rechecks on focus', async t => {
  const inputListeners = new Map();
  let focusListener;
  const input = { addEventListener(event, listener) { inputListeners.set(event, listener); } };
  const classes = new Set();
  const hint = {
    classList: {
      toggle(name, enabled) {
        if (enabled) classes.add(name);
        else classes.delete(name);
      },
    },
  };
  const link = { removeAttribute(name) { delete this[name]; } };
  const controls = new Map([
    ['livekit-url-input', input], ['livekit-cert-hint', hint], ['livekit-cert-link', link],
  ]);
  const previousDocument = globalThis.document;
  const previousWindow = globalThis.window;
  t.after(() => {
    globalThis.document = previousDocument;
    globalThis.window = previousWindow;
  });
  globalThis.document = { getElementById: id => controls.get(id) ?? { addEventListener() {} } };
  globalThis.window = {
    location: new URL('https://example.test:8080/'),
    addEventListener(event, listener) {
      assert.equal(event, 'focus');
      focusListener = listener;
    },
  };
  let reply = () => Promise.reject(new TypeError('HTTPS certificate rejected'));
  const probe = t.mock.method(globalThis, 'fetch', () => reply());

  const model = createBaseModel();
  model.liveKitURL = 'wss://livekit.example.test';
  model.developmentCA = true;
  wireBaseEvents(model, {});
  assert.equal(hint.hidden, false);
  assert.equal(link.href, 'https://livekit.example.test/');
  assert.equal(probe.mock.callCount(), 1);
  assert.equal(probe.mock.calls[0].arguments[0], link.href);

  function edit(value, expectedHref) {
    inputListeners.get('input')({ target: { value } });
    assert.equal(hint.hidden, expectedHref === undefined);
    assert.equal(link.href, expectedHref);
  }

  model.developmentCA = false;
  edit('wss://livekit.example.test:7883');
  await focusListener();
  assert.equal(probe.mock.callCount(), 1);
  model.developmentCA = true;
  edit(' wss://example.test:7883/tenant/rtc?access_token=private#settings ', 'https://example.test:7883/');
  assert.equal(probe.mock.callCount(), 1);
  await inputListeners.get('change')();
  const [url, options] = probe.mock.calls[1].arguments;
  assert.equal(url, 'https://example.test:7883/');
  assert.equal(options.mode, 'no-cors');
  assert.equal(options.credentials, 'omit');
  assert.equal(options.cache, 'no-store');
  assert.equal(link.textContent, 'accept the LiveKit cert');
  assert.equal(classes.has('cert-accepted'), false);

  reply = () => Promise.resolve({ type: 'opaque' });
  await focusListener();
  assert.equal(link.textContent, '✓ LiveKit cert accepted');
  assert.equal(classes.has('cert-accepted'), true);

  await inputListeners.get('blur')();
  assert.equal(probe.mock.callCount(), 3);
  edit('wss://');
  edit('wss://example.test:7883', 'https://example.test:7883/');
  assert.equal(link.textContent, 'accept the LiveKit cert');
  await inputListeners.get('blur')();
  assert.equal(probe.mock.callCount(), 4);
  assert.equal(link.textContent, '✓ LiveKit cert accepted');

  let finish;
  reply = () => new Promise(resolve => { finish = resolve; });
  const oldCheck = focusListener();
  edit('wss://[2001:db8::1]:8080/tenant', 'https://[2001:db8::1]:8080/');
  assert.equal(probe.mock.calls.at(-1).arguments[1].signal.aborted, true);
  finish({ type: 'opaque' });
  await oldCheck;
  assert.equal(link.textContent, 'accept the LiveKit cert');
  assert.equal(classes.has('cert-accepted'), false);

  reply = () => Promise.resolve({ type: 'opaque' });
  await focusListener();
  assert.equal(link.textContent, '✓ LiveKit cert accepted');
  reply = () => Promise.reject(new TypeError('HTTPS certificate rejected'));
  await focusListener();
  assert.equal(link.textContent, 'accept the LiveKit cert');
  assert.equal(classes.has('cert-accepted'), false);

  edit('wss://example.test:8080');
  const checksBeforeFocus = probe.mock.callCount();
  await focusListener();
  assert.equal(probe.mock.callCount(), checksBeforeFocus);
  edit('wss://[2001:db8::1]:8080/tenant', 'https://[2001:db8::1]:8080/');
  edit('wss://');
  edit('https://example.test:7883', 'https://example.test:7883/');
  edit('ws://example.test:7880');
  edit('https://example.test:7883', 'https://example.test:7883/');
  edit('  ');

  globalThis.window.location = new URL('https://example.test:9090/');
  edit('wss://example.test:9090');
  globalThis.window.location = new URL('https://example.test/');
  edit('wss://example.test');
  globalThis.window.location = new URL('http://example.test:8080/');
  edit('wss://example.test:8080', 'https://example.test:8080/');
  model.developmentCA = false;
  edit('wss://example.test:8080');
});

test('CloudXR uses the shared certificate status and resets it when the link is hidden', async t => {
  const toggle = t.mock.fn();
  const hint = { classList: { toggle } };
  const link = { removeAttribute(name) { delete this[name]; } };
  const oldDocument = globalThis.document;
  const oldWindow = globalThis.window;
  t.after(() => {
    globalThis.document = oldDocument;
    globalThis.window = oldWindow;
  });
  const controls = new Map([['xr-cert-hint', hint], ['xr-cert-link', link]]);
  globalThis.document = { getElementById: id => controls.get(id) };
  globalThis.window = { addEventListener() {} };
  const probe = t.mock.method(globalThis, 'fetch', async () => ({ type: 'opaque' }));

  const certificate = wireCertificateLink('xr', 'CloudXR');
  assert.ok(certificate);
  assert.equal(certificate.setURL('https://example.test:48322/'), true);
  assert.equal(hint.hidden, false);
  assert.equal(link.href, 'https://example.test:48322/');
  assert.equal(certificate.setURL(link.href), false);
  await certificate.check();
  assert.equal(probe.mock.calls[0].arguments[0], link.href);
  assert.equal(link.textContent, '✓ CloudXR cert accepted');
  assert.deepEqual(toggle.mock.calls.at(-1).arguments, ['cert-accepted', true]);

  assert.equal(certificate.setURL(''), true);
  assert.equal(hint.hidden, true);
  assert.equal(link.href, undefined);
  assert.equal(link.textContent, 'accept the CloudXR cert');
  assert.deepEqual(toggle.mock.calls.at(-1).arguments, ['cert-accepted', false]);
});

test('Browser sample pages wire the certificate links', () => {
  for (const sample of ['web', 'web-xr']) {
    const html = readFileSync(new URL(`../../client-samples/${sample}/index.html`, import.meta.url), 'utf8');
    for (const prefix of sample === 'web' ? ['livekit'] : ['livekit', 'xr']) {
      const id = prefix + '-cert-hint';
      const hint = html.match(/<p\b[^>]*>[\s\S]*?<\/p>/g).find(paragraph => paragraph.includes('id="' + id + '"'));
      assert.ok(hint, id);
      if (prefix === 'livekit') assert.match(hint, /^<p\b[^>]*\shidden(\s|>|=)/);
      const link = hint.match(/<a\b[^>]*>/g).find(anchor => anchor.includes('id="' + prefix + '-cert-link"'));
      assert.ok(link, id);
      assert.match(link, /\btarget="_blank"/);
      assert.match(link, /\brel="([^"]*\bnoopener\b)([^"]*\bnoreferrer\b)[^"]*"/);
      assert.equal(hint.match(/class="cert-instructions"/g)?.length, 2);
    }
  }
});

test('CloudXR signaling shares the certificate only on the page origin', () => {
  assert.equal(isSharedCloudXROrigin(new URL('https://example.test:8080/'), 'EXAMPLE.TEST', 8080), true);
  assert.equal(isSharedCloudXROrigin(new URL('https://example.test/'), 'example.test', 443), true);
  assert.equal(isSharedCloudXROrigin(new URL('https://example.test:8080/'), 'example.test', 48322), false);
  assert.equal(isSharedCloudXROrigin(new URL('http://example.test:8080/'), 'example.test', 8080), false);
});

test('CloudXR retains the configured port and gives host-specific certificate guidance', () => {
  const page = new URL('https://example.test:8080/');
  assert.deepEqual(cloudXRConnectionOptions(page, 8080, '', ''), {
    host: 'example.test', port: 8080, certificate: 'shared',
  });
  for (const typedPort of ['not-a-port', '70000', '-1', '1.5']) {
    assert.equal(cloudXRConnectionOptions(page, 8080, '', typedPort).port, 8080);
  }
  assert.equal(cloudXRConnectionOptions(page, 8080, '', '65535').port, 65535);
  assert.equal(cloudXRConnectionOptions(page, 8080, '192.168.1.100', '', true).certificate, 'page-host');
  assert.equal(cloudXRConnectionOptions(page, 8080, '192.168.1.100', '').certificate, 'separate');
  assert.equal(cloudXRConnectionOptions(page, 8080, '192.168.1.100', '48322', true).certificate, 'separate');
  for (const invalidPort of [null, '8080', 0, 65536]) {
    assert.equal(cloudXRConnectionOptions(page, invalidPort, '', '').port, 48322);
  }
  assert.equal(cloudXRConnectionOptions(new URL('https://example.test'), 443, 'other.test', '', true).certificate,
    'page-host');
});

test('host-only configuration uses the stock sample WSS port', () => {
  const secure = new LiveKitConfig({ host: 'localhost', token: 'jwt' });
  assert.equal(secure.secure, true);
  assert.equal(secure.port, 8080);

  const plaintext = new LiveKitConfig({ host: 'localhost', secure: false, token: 'jwt' });
  assert.equal(plaintext.secure, false);
  assert.equal(plaintext.port, 7880);
});

test('browser config reports malformed JSON and invalid fields', async t => {
  const previousWindow = globalThis.window;
  t.after(() => { globalThis.window = previousWindow; });
  globalThis.window = { location: new URL('https://localhost:8080/index.html') };
  for (const [response, error] of [
    [new Response(null, { status: 500 }), /Could not load/],
    [new Response('{', { headers: { 'content-type': 'application/json' } }), /valid JSON/],
    [Response.json({ tokenURL: 7883 }), /configured endpoint/],
  ]) {
    const fetch = t.mock.method(globalThis, 'fetch', async () => response);
    await assert.rejects(loadConnectionDefaults(createBaseModel()), error);
    fetch.mock.restore();
  }
});

test('browser rejects malformed signaling and token URLs before connecting', async t => {
  for (const liveKitURL of [
    'example.com', 'wss:example.com', 'https://example.com', 'wss://user@example.com',
    'wss://example.com?a=1', 'wss://example.com#fragment', 'wss://example.com:0',
  ]) {
    const backend = new LiveKitBackend({ liveKitURL, token: 'test-token' });
    await assert.rejects(backend.connect({}), { code: 'invalidLiveKitURL' });
  }
  const oldRoom = globalThis.__livekitRoom;
  t.after(() => { globalThis.__livekitRoom = oldRoom; });
  globalThis.__livekitRoom = makeRoom();
  const backend = new LiveKitBackend({
    liveKitURL: 'wss://livekit.example',
    tokenURL: 'https://private:secret@issuer.example/token',
  });
  await assert.rejects(backend.connect({}), error => {
    assert.equal(error.code, 'invalidTokenURL');
    assert.doesNotMatch(error.message, /secret/);
    return true;
  });
  await backend.disconnect();
});

function installMediaDevices(getUserMedia) {
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { mediaDevices: { getUserMedia } },
  });
}

class FakeClassList {
  values = new Set();

  add(value) {
    this.values.add(value);
  }

  remove(value) {
    this.values.delete(value);
  }
}

function installAppBrowser(model) {
  const previewCard = { style: {} };
  const video = {
    classList: new FakeClassList(),
    closest: () => previewCard,
    onresize: null,
    srcObject: null,
    style: {},
    videoHeight: 0,
    videoWidth: 0,
  };
  const element = () => ({
    classList: new FakeClassList(),
    style: {},
    textContent: '',
  });
  globalThis.__elements = new Map([
    ['camera-preview', video],
    ['captured-preview', {
      classList: new FakeClassList(),
      removeAttribute() {},
      src: '',
    }],
    ['preview-placeholder', element()],
    ['preview-live-badge', element()],
    ['agent-response-text', element()],
    ['error-toast', element()],
  ]);
  globalThis.__appBaseModel = model;
  globalThis.window = {
    addEventListener: () => {},
  };
  globalThis.MediaStream = class {
    constructor(tracks) {
      this.tracks = tracks;
    }

    getVideoTracks() {
      return this.tracks;
    }
  };
  return { previewCard, video };
}

test('primes remote audio on connect and retries before sending', async (t) => {
  const { backend, room } = await connectedBackend(t, async () => {});

  assert.equal(room.startAudioCalls, 1);
  await backend.send('hello');
  assert.equal(room.startAudioCalls, 2);
});

test('preserves __proto__ as an ordinary file attribute', async (t) => {
  const { backend, room } = await connectedBackend(t, async () => {});
  const attributes = JSON.parse('{"__proto__":"request-value"}');

  await backend.sendBytes(new Uint8Array([1]), {
    topic: 'image.response',
    name: 'capture.png',
    mimeType: 'image/png',
    attributes,
  });

  const wireAttributes = room.streamedByteOptions[0].attributes;
  assert.equal(Object.hasOwn(wireAttributes, '__proto__'), true);
  assert.equal(wireAttributes.__proto__, 'request-value');
  assert.equal(wireAttributes['_streamkit.topic'], 'image.response');
});

test('publishes and previews the captured full-frame camera track', async (t) => {
  const capturedTracks = [makeMediaTrack(), makeMediaTrack()];
  let currentTrack = capturedTracks[0];
  const captureConstraints = [];
  const publishedTracks = [];
  const publishedWrappers = [];
  installMediaDevices(async constraints => {
    captureConstraints.push(constraints);
    return { getVideoTracks: () => [currentTrack] };
  });

  const { backend, room } = await connectedBackend(t, async mediaTrack => {
    publishedTracks.push(mediaTrack);
    const wrapper = makePublishedTrack(mediaTrack);
    publishedWrappers.push(wrapper);
    return { videoTrack: wrapper };
  });
  const model = {
    agentResponse: null,
    isCameraActive: false,
    selectedCameraId: 'camera-7',
    session: backend,
  };
  const { previewCard, video } = installAppBrowser(model);
  await import(`../../client-samples/web/App/app.js?test=${Date.now()}`);

  await globalThis.__appActions.startCamera();

  assert.deepEqual(captureConstraints[0], {
    audio: false,
    video: { deviceId: { exact: 'camera-7' }, resizeMode: 'none' },
  });
  assert.equal(publishedTracks[0], capturedTracks[0]);
  assert.equal(backend.cameraTrack, capturedTracks[0]);
  assert.equal(video.srcObject.getVideoTracks()[0], capturedTracks[0]);
  assert.equal(previewCard.style.aspectRatio, '1280 / 720');

  await globalThis.__appActions.stopCamera();

  assert.equal(capturedTracks[0].stopCount, 1);
  assert.equal(publishedWrappers[0].stopCount, 1);
  assert.equal(room.unpublishedTracks[0], publishedWrappers[0]);
  assert.equal(video.srcObject, null);
  assert.equal(video.onresize, null);
  assert.equal(previewCard.style.aspectRatio, '');

  currentTrack = capturedTracks[1];
  await globalThis.__appActions.startCamera();
  assert.equal(video.srcObject.getVideoTracks()[0], capturedTracks[1]);

  await globalThis.__appActions.disconnect();

  assert.equal(capturedTracks[1].stopCount, 1);
  assert.equal(publishedWrappers[1].stopCount, 1);
  assert.equal(video.srcObject, null);
  assert.equal(video.onresize, null);
  assert.equal(previewCard.style.aspectRatio, '');
});

test('stops the captured camera track when LiveKit publication fails', async (t) => {
  const mediaTrack = makeMediaTrack();
  installMediaDevices(async () => ({ getVideoTracks: () => [mediaTrack] }));
  const failure = new Error('publication failed');
  const { backend } = await connectedBackend(t, async () => {
    throw failure;
  });

  await assert.rejects(backend.startCamera({ facing: 'environment' }), failure);

  assert.equal(mediaTrack.stopCount, 1);
  assert.equal(backend.cameraTrack, null);
});

test('camera encoding presets reach publication and reset on restart without constraining capture', async (t) => {
  const captured = [];
  const publications = [];
  installMediaDevices(async constraints => {
    captured.push(constraints);
    return { getVideoTracks: () => [makeMediaTrack()] };
  });
  const { backend } = await connectedBackend(t, async (track, options) => {
    publications.push(options);
    return { videoTrack: makePublishedTrack(track) };
  });
  const session = new StreamSession(backend);
  await session.startCamera(new CameraConfig({
    encoding: new CameraEncodingConfig({ ...CameraEncodingConfig.detail, maxFramerate: 10 }),
  }));
  assert.deepEqual(publications[0], {
    source: 'camera', videoEncoding: { maxBitrate: 3_000_000, maxFramerate: 10 },
    simulcast: false, degradationPreference: 'maintain-resolution',
  });
  for (const [encoding, expected] of [
    [CameraEncodingConfig.motion, 'maintain-framerate'],
    [CameraEncodingConfig.balanced, 'balanced'],
  ]) {
    await session.startCamera(new CameraConfig({ encoding }));
    assert.equal(publications.at(-1).degradationPreference, expected);
    assert.equal('simulcast' in publications.at(-1), false);
  }
  await session.startCamera(new CameraConfig());
  assert.deepEqual(publications.at(-1), { source: 'camera' });
  await session.startCamera(new CameraConfig({ encoding: new CameraEncodingConfig({ maxFramerate: 5 }) }));
  assert.deepEqual(publications.at(-1).videoEncoding, { maxBitrate: 3_000_000, maxFramerate: 5 });
  assert.deepEqual(publications.at(-1).videoSimulcastLayers.map(layer => layer.encoding.maxBitrate), [160000, 450000]);
  for (const constraints of captured) {
    assert.deepEqual(constraints, { audio: false, video: { facingMode: 'user', resizeMode: 'none' } });
  }
});

test('invalid encoding is rejected before capture or stopping an active camera', async (t) => {
  const mediaTrack = makeMediaTrack();
  let captures = 0;
  installMediaDevices(async () => {
    captures += 1;
    return { getVideoTracks: () => [mediaTrack] };
  });
  const { backend, room } = await connectedBackend(t, async track => ({ videoTrack: makePublishedTrack(track) }));
  await backend.startCamera();
  for (const maxFramerate of [0, -1, NaN, Infinity, 1.5, '10']) {
    await assert.rejects(backend.startCamera({ encoding: { maxFramerate } }), RangeError);
  }
  await assert.rejects(backend.startCamera({ encoding: { maxBitrateBps: 0 } }), RangeError);
  await assert.rejects(backend.startCamera({ encoding: { qualityPreference: 'unknown' } }), TypeError);
  await assert.rejects(backend.startCamera({ encoding: { simulcast: 'false' } }), TypeError);
  assert.equal(captures, 1);
  assert.equal(mediaTrack.stopCount, 0);
  assert.equal(room.unpublishedTracks.length, 0);
  assert.equal(backend.cameraTrack, mediaTrack);
});

test('simulcast budgets retain SDK layers but never exceed the configured primary', async (t) => {
  const publications = [];
  const customLayers = [
    { width: 240, height: 180, encoding: { maxBitrate: 20000, maxFramerate: 15, priority: 'low' } },
    { width: 480, height: 360, encoding: { maxBitrate: 330000, maxFramerate: 20 } },
  ];
  const snapshot = structuredClone(customLayers);
  const policy = new CameraEncodingConfig({ maxBitrateBps: 50000 });
  const custom = cameraPublishOptions(policy, { width: 1280, height: 960 }, {
    simulcast: true, videoSimulcastLayers: customLayers,
  });
  assert.deepEqual(custom.videoSimulcastLayers.map(layer => layer.encoding.maxBitrate), [3030, 50000]);
  assert.deepEqual(custom.videoSimulcastLayers.map(layer => [layer.width, layer.height]), [[240, 180], [480, 360]]);
  assert.equal(custom.videoSimulcastLayers[0].encoding.priority, 'low');
  assert.deepEqual(customLayers, snapshot);
  assert.equal('videoSimulcastLayers' in cameraPublishOptions(
    new CameraEncodingConfig({ simulcast: false }), { width: 1280, height: 720 }, { simulcast: true },
  ), false);
  assert.deepEqual(cameraPublishOptions(null, {}, { simulcast: true, videoSimulcastLayers: customLayers }), {});
  installMediaDevices(async () => ({ getVideoTracks: () => [makeMediaTrack()] }));
  const { backend } = await connectedBackend(t, async (track, options) => {
    publications.push(options);
    return { videoTrack: makePublishedTrack(track) };
  });
  await backend.startCamera({ encoding: policy });
  assert.deepEqual(publications[0].videoSimulcastLayers.map(layer => layer.encoding.maxBitrate), [17777, 50000]);
  assert.equal(publications[0].videoEncoding.maxBitrate, 50000);
  assert.deepEqual(publications[0].videoSimulcastLayers.map(layer => [layer.width, layer.height]), [[320, 180], [640, 360]]);
  assert.throws(() => cameraPublishOptions(new CameraEncodingConfig({ maxBitrateBps: 1 }),
                                          { width: 1280, height: 720 }, { simulcast: true }), RangeError);
  const equal = cameraPublishOptions(policy, { width: 1280, height: 720 }, {
    simulcast: true, videoSimulcastLayers: [
      { width: 320, height: 180, encoding: { maxBitrate: 160000, maxFramerate: 20 } },
      { width: 640, height: 360, encoding: { maxBitrate: 160000, maxFramerate: 20 } },
    ],
  });
  assert.deepEqual(equal.videoSimulcastLayers.map(layer => layer.encoding.maxBitrate), [50000, 50000]);
  const large = cameraPublishOptions(policy, { width: 1280, height: 720 }, {
    simulcast: true, videoSimulcastLayers: [
      { width: 320, height: 180, encoding: { maxBitrate: Number.MAX_SAFE_INTEGER - 1, maxFramerate: 20 } },
      { width: 640, height: 360, encoding: { maxBitrate: Number.MAX_SAFE_INTEGER, maxFramerate: 20 } },
    ],
  });
  assert.deepEqual(large.videoSimulcastLayers.map(layer => layer.encoding.maxBitrate), [49999, 50000]);
});

test('reports the highest selected-transport RTT and all inbound-track jitter', async (t) => {
  const report = new Map([
    ['transport', {
      id: 'transport', type: 'transport', selectedCandidatePairId: 'active-pair',
    }],
    ['transport-2', {
      id: 'transport-2', type: 'transport', selectedCandidatePairId: 'active-pair-2',
    }],
    ['stale-pair', {
      id: 'stale-pair', type: 'candidate-pair', state: 'succeeded',
      currentRoundTripTime: 0.9,
    }],
    ['active-pair', {
      id: 'active-pair', type: 'candidate-pair', nominated: false,
      currentRoundTripTime: 0.042,
    }],
    ['active-pair-2', {
      id: 'active-pair-2', type: 'candidate-pair', nominated: false,
      currentRoundTripTime: 0.055,
    }],
    ['inbound-audio', { id: 'inbound-audio', type: 'inbound-rtp', jitter: 0.003 }],
    ['inbound-video', { id: 'inbound-video', type: 'inbound-rtp', jitter: 0.007 }],
  ]);
  const track = { getRTCStatsReport: async () => report };
  let resolveMetrics;
  const metricsPromise = new Promise(resolve => { resolveMetrics = resolve; });

  await connectedBackend(t, async () => {}, {
    quality: 'good',
    remoteTracks: [track],
    configure: backend => { backend.onNetworkMetrics = resolveMetrics; },
  });

  const metrics = await metricsPromise;
  assert.equal(metrics.quality, 'good');
  assert.equal(metrics.roundTripTimeMs, 55);
  assert.equal(metrics.receiveJitterMs, 7);
});

test('maps network quality and rejects invalid RTC measurements', async (t) => {
  const invalidReport = new Map([
    ['pair', {
      id: 'pair', type: 'candidate-pair', nominated: true,
      currentRoundTripTime: Number.POSITIVE_INFINITY,
    }],
    ['inbound', { id: 'inbound', type: 'inbound-rtp', jitter: -1 }],
  ]);
  const track = { getRTCStatsReport: async () => invalidReport };

  for (const [quality, expected] of [
    ['excellent', 'excellent'],
    ['good', 'good'],
    ['poor', 'poor'],
    ['lost', 'lost'],
    ['unknown', 'unknown'],
    ['unexpected', 'unknown'],
  ]) {
    let resolveMetrics;
    const metricsPromise = new Promise(resolve => { resolveMetrics = resolve; });
    await connectedBackend(t, async () => {}, {
      quality,
      localTracks: [track],
      configure: backend => { backend.onNetworkMetrics = resolveMetrics; },
    });
    const metrics = await metricsPromise;
    assert.equal(metrics.quality, expected);
    assert.equal(metrics.roundTripTimeMs, null);
    assert.equal(metrics.receiveJitterMs, null);
  }
});

test('stops network polling after a terminal room disconnect', async (t) => {
  let statsCalls = 0;
  const track = {
    async getRTCStatsReport() {
      statsCalls += 1;
      return new Map();
    },
  };
  const { room } = await connectedBackend(t, async () => {}, { localTracks: [track] });
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(statsCalls, 1);

  room.state = 'disconnected';
  room.emit('connectionStateChanged', 'disconnected');
  await new Promise(resolve => setTimeout(resolve, 1_100));

  assert.equal(statsCalls, 1);
});

test('routes capture responses through the private byte-stream writer', async (t) => {
  const writes = [];
  const closes = [];
  const wireOptions = [];
  const { backend } = await connectedBackend(t, async () => {}, {
    hubIdentity: 'hub-1',
    streamBytes: async options => {
      wireOptions.push(options);
      return {
        info: { id: 'stream-1' },
        async write(data) { writes.push([...data]); },
        async close(reason) { closes.push(reason); },
      };
    },
  });

  const streamId = await backend[INTERNAL_SEND_BYTE_STREAM](new Uint8Array([1, 2, 3]), {
    topic: 'camera.capture.response',
    attributes: { request_id: 'capture-1' },
    mimeType: 'image/jpeg',
    name: 'capture.jpg',
  });

  assert.equal(streamId, 'stream-1');
  assert.deepEqual(writes, [[1, 2, 3]]);
  assert.deepEqual(closes, [undefined]);
  assert.deepEqual(wireOptions, [{
    topic: 'camera.capture.response',
    attributes: { request_id: 'capture-1' },
    destinationIdentities: ['hub-1'],
    mimeType: 'image/jpeg',
    name: 'capture.jpg',
    totalSize: 3,
  }]);
});

test('cancels an in-flight image capture on terminal disconnect', async () => {
  let resolveStarted;
  const started = new Promise(resolve => { resolveStarted = resolve; });
  let aborted = false;
  let imagesSent = 0;
  const backend = {
    async disconnect() {},
    async [INTERNAL_SEND_BYTE_STREAM]() { imagesSent += 1; },
  };
  const session = new StreamSession(backend);
  session.onImageCaptureRequested = ({ signal }) => new Promise((resolve, reject) => {
    resolveStarted();
    signal.addEventListener('abort', () => {
      aborted = true;
      reject(new DOMException('Capture cancelled', 'AbortError'));
    }, { once: true });
  });

  backend.onDataReceived(
    'camera.capture.request',
    new TextEncoder().encode('{"version":1,"request_id":"capture-1","timeout_ms":5000}'),
  );
  await started;
  backend.onConnectionStateChanged(ConnectionState.DISCONNECTED);
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(aborted, true);
  assert.equal(imagesSent, 0);
});

test('returns a rejection response when image capture is unavailable', async () => {
  const responses = [];
  const backend = {
    async [INTERNAL_SEND_BYTE_STREAM](data, request) { responses.push({ data, request }); },
  };
  new StreamSession(backend);

  backend.onDataReceived(
    'camera.capture.request',
    new TextEncoder().encode('{"version":1,"request_id":"capture-1","timeout_ms":5000}'),
  );
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(responses.length, 1);
  assert.equal(responses[0].request.attributes.request_id, 'capture-1');
  assert.equal(
    responses[0].request.mimeType,
    'application/vnd.xr-ai.capture-rejection+json',
  );
  assert.deepEqual(
    JSON.parse(new TextDecoder().decode(responses[0].data)),
    { version: 1, status: 'rejected' },
  );
});

test('camera modes are exclusive and survive disconnect', async () => {
  const saved = new Map();
  globalThis.window = {
    location: new URL('https://localhost:8080/'),
    localStorage: {
      getItem: key => saved.get(key) ?? null,
      setItem: (key, value) => saved.set(key, value),
    },
  };
  const handler = async () => ({ data: new Uint8Array([1]), mimeType: 'image/jpeg' });
  const session = {
    onImageCaptureRequested: null,
    async disconnect() {},
  };
  const model = {
    cameraMode: 'off',
    connectionState: ConnectionState.CONNECTED,
    imageCaptureHandler: handler,
    isCameraActive: false,
    session,
    captureSequence: 0,
    capturedImageURL: null,
  };
  let starts = 0;
  let stops = 0;
  const actions = {
    render() {},
    async startCamera() {
      starts += 1;
      model.isCameraActive = true;
    },
    async stopCamera() {
      stops += 1;
      model.isCameraActive = false;
    },
  };

  await setCameraMode(model, 'on-demand', actions);
  assert.equal(session.onImageCaptureRequested, handler);
  assert.equal(starts, 0);

  await setCameraMode(model, 'live', actions);
  assert.equal(session.onImageCaptureRequested, null);
  assert.equal(starts, 1);

  await setCameraMode(model, 'off', actions);
  assert.equal(stops, 1);
  assert.equal(saved.get('streamkit.cameraMode'), 'off');

  await setCameraMode(model, 'on-demand', actions);
  await disconnectApp(model, () => {});
  assert.equal(model.cameraMode, 'on-demand');
  assert.equal(saved.get('streamkit.cameraMode'), 'on-demand');
  assert.equal(createBaseModel().cameraMode, 'on-demand');
});

test('an accepted capture finishes after Off while new requests are rejected', async () => {
  let resolveStarted;
  const started = new Promise(resolve => { resolveStarted = resolve; });
  let finishCapture;
  const pendingImage = new Promise(resolve => { finishCapture = resolve; });
  let acceptedSignal;
  const responses = [];
  const backend = {
    async [INTERNAL_SEND_BYTE_STREAM](data, request) { responses.push({ data, request }); },
  };
  const session = new StreamSession(backend);
  const handler = ({ signal }) => {
    acceptedSignal = signal;
    resolveStarted();
    return pendingImage;
  };
  const model = {
    cameraMode: 'on-demand',
    connectionState: ConnectionState.CONNECTED,
    imageCaptureHandler: handler,
    isCameraActive: false,
    session,
  };
  session.onImageCaptureRequested = handler;

  backend.onDataReceived(
    'camera.capture.request',
    new TextEncoder().encode('{"version":1,"request_id":"accepted","timeout_ms":5000}'),
  );
  await started;
  await setCameraMode(model, 'off', {
    render() {},
    async startCamera() {},
    async stopCamera() {},
  });

  assert.equal(acceptedSignal.aborted, false);
  finishCapture({ data: new Uint8Array([1, 2, 3]), mimeType: 'image/jpeg' });
  await new Promise(resolve => setTimeout(resolve, 0));
  backend.onDataReceived(
    'camera.capture.request',
    new TextEncoder().encode('{"version":1,"request_id":"new","timeout_ms":5000}'),
  );
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(responses.length, 2);
  assert.equal(responses[0].request.attributes.request_id, 'accepted');
  assert.equal(responses[0].request.mimeType, 'image/jpeg');
  assert.equal(responses[1].request.attributes.request_id, 'new');
  assert.equal(
    responses[1].request.mimeType,
    'application/vnd.xr-ai.capture-rejection+json',
  );
});

test('camera mode transitions reconcile a newer Live selection after shutdown', async () => {
  let releaseStop;
  const stopGate = new Promise(resolve => { releaseStop = resolve; });
  let resolveStopStarted;
  const stopStarted = new Promise(resolve => { resolveStopStarted = resolve; });
  const model = {
    cameraMode: 'live',
    connectionState: ConnectionState.CONNECTED,
    imageCaptureHandler: async () => ({ data: new Uint8Array([1]), mimeType: 'image/jpeg' }),
    isCameraActive: true,
    session: { onImageCaptureRequested: null },
  };
  let starts = 0;
  const actions = {
    render() {},
    async startCamera() {
      if (model.isCameraActive) return;
      starts += 1;
      model.isCameraActive = true;
    },
    async stopCamera() {
      resolveStopStarted();
      await stopGate;
      model.isCameraActive = false;
    },
  };

  const selectOff = setCameraMode(model, 'off', actions);
  await stopStarted;
  const selectLive = setCameraMode(model, 'live', actions);
  releaseStop();
  await Promise.all([selectOff, selectLive]);

  assert.equal(model.cameraMode, 'live');
  assert.equal(model.isCameraActive, true);
  assert.equal(starts, 1);
});

test('failed live camera start falls back to persisted Off mode', async () => {
  const saved = new Map();
  globalThis.window = {
    isSecureContext: true,
    localStorage: {
      getItem: key => saved.get(key) ?? null,
      setItem: (key, value) => saved.set(key, value),
    },
  };
  installMediaDevices(async () => ({ getVideoTracks: () => [] }));
  const failure = new Error('permission denied');
  const model = {
    cameraMode: 'live',
    connectionState: ConnectionState.CONNECTED,
    isCameraActive: false,
    selectedCameraId: 'camera-1',
    session: {
      onImageCaptureRequested: null,
      async startCamera() { throw failure; },
    },
  };
  let shownError;

  await startAppCamera(model, {
    render() {},
    showError(message) { shownError = message; },
    async enumerateCameras() {},
  });

  assert.equal(shownError, String(failure));
  assert.equal(model.isCameraActive, false);
  assert.equal(model.cameraMode, 'off');
  assert.equal(saved.get('streamkit.cameraMode'), 'off');
});
