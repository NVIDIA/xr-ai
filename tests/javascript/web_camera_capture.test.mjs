// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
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
const { CameraConfig, CameraEncodingConfig } = await import(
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
  resolvedTokenURL,
  disconnect: disconnectApp,
  setCameraMode,
  startCamera: startAppCamera,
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

test('stock connection defaults follow the page origin', (t) => {
  t.mock.method(globalThis, 'fetch', () => assert.fail('sample defaults require no fetch'));
  globalThis.window = { location: new URL('https://sample.example:8080/') };
  const model = createBaseModel();
  assert.equal(model.host, 'sample.example');
  assert.equal(model.port, 8080);
  assert.equal(model.secure, true);
  assert.equal(resolvedTokenURL(model), 'https://sample.example:8080/token');
});

test('the sample may configure signaling and token URLs independently', () => {
  const previousDocument = globalThis.document;
  globalThis.window = { location: new URL('https://sample.example:8080/') };
  const endpoints = {
    'meta[name="xr-ai-livekit-url"]': 'wss://rtc.example:7883/',
    'meta[name="xr-ai-token-url"]': 'https://issuer.example/room-token',
  };
  globalThis.document = { querySelector: selector => ({ content: endpoints[selector] }) };
  try {
    const model = createBaseModel();
    assert.equal(model.host, 'rtc.example');
    assert.equal(model.port, 7883);
    assert.equal(model.secure, true);
    assert.equal(resolvedTokenURL(model), 'https://issuer.example/room-token');
  } finally {
    globalThis.document = previousDocument;
  }
});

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
    location: { hostname: 'localhost', port: '8080', protocol: 'https:' },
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
