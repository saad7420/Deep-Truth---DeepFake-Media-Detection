import type { MediaType } from '../types';

export type MediaEl = HTMLVideoElement | HTMLImageElement | HTMLAudioElement;
type Target =
  | { kind: 'file'; url: string; mediaType: MediaType }
  | { kind: 'open'; url: string; label: string }
  | { kind: 'sample'; url: string; player: HTMLVideoElement }
  | { kind: 'unavailable'; reason: string };

const onHost = (host: string, domain: string) => host === domain || host.endsWith('.' + domain);
const youtube = () => onHost(location.hostname, 'youtube.com');
const instagram = () => onHost(location.hostname, 'instagram.com');

function playerTarget(player: HTMLVideoElement): Target {
  const src = player.currentSrc || player.src || player.querySelector('source')?.src;
  if (src && /^https?:/i.test(src) && !/\.m3u8(?:[?#]|$)|\.mpd(?:[?#]|$)/i.test(src))
    return { kind: 'file', mediaType: 'video', url: src };
  if (player.srcObject || src || player.readyState >= 2)
    return { kind: 'sample', player, url: src || location.href };
  return { kind: 'unavailable', reason: 'Start the video, then verify it from its player.' };
}

function directVideo(url: URL): boolean {
  return /\.(mp4|webm|mov)$/i.test(url.pathname) ||
    (onHost(url.hostname, 'googlevideo.com') && url.pathname === '/videoplayback' &&
     url.searchParams.get('mime')?.startsWith('video/') === true);
}

function previewTarget(img: HTMLImageElement): Target | undefined {
  const link = img.closest<HTMLAnchorElement>('a[href]');
  let url = link?.protocol === 'https:' || link?.protocol === 'http:' ? new URL(link.href) : null;
  const src = img.currentSrc || img.src;
  if (!url && /^https?:/i.test(src)) url = new URL(src);
  if (url && directVideo(url)) return { kind: 'file', mediaType: 'video', url: url.href };
  if (youtube()) {
    const videoLink = url && onHost(url.hostname, 'youtube.com') &&
      (/^\/shorts\/[\w-]+/.test(url.pathname) || (url.pathname === '/watch' && url.searchParams.has('v')));
    if (!videoLink) {
      // Shorts shelves also render thumbnails outside their navigation anchor.
      const thumb = (img.currentSrc || img.src).match(/^https:\/\/(?:[\w-]+\.)*ytimg\.com\/(?:vi|vi_webp|an_webp)\/([\w-]{11})\//);
      if (!thumb) return;
      url = new URL('/watch?v=' + thumb[1], location.origin);
    }
    const id = (link: URL) => link.pathname.match(/^\/shorts\/([\w-]+)/)?.[1] ?? link.searchParams.get('v');
    if (url && id(url) === id(new URL(location.href))) {
      const player = document.querySelector<HTMLVideoElement>(
        'ytd-reel-video-renderer[is-active] video, #movie_player video',
      );
      if (player) return playerTarget(player);
      return { kind: 'unavailable', reason: 'Start the video and verify it from its player.' };
    }
    const inline = link?.querySelector('video');
    if (inline && (inline.currentSrc || inline.src || inline.srcObject)) return playerTarget(inline);
    return { kind: 'open', url: url!.href, label: 'Open video to verify' };
  }
  if (!instagram()) return;
  const post = url && onHost(url.hostname, 'instagram.com') &&
    url.pathname.match(/^\/(?:[\w.]+\/)?(reels?|tv|p)\/([\w-]+)\/?$/);
  if (post && url) {
    const player = link?.querySelector('video');
    if (player && (player.currentSrc || player.srcObject || player.src)) return playerTarget(player);
    if (url.pathname.replace(/\/$/, '') !== location.pathname.replace(/\/$/, ''))
      return { kind: 'open', url: url.href, label: post[1] === 'p' ? 'Open post to verify' : 'Open reel to verify' };
    if (post[1] !== 'p') return { kind: 'unavailable', reason: 'Start the reel and verify it from its video player.' };
  }
  // Some overlays place the poster next to the player instead of inside a link.
  const sibling = img.parentElement?.querySelector(':scope > video');
  if (sibling instanceof HTMLVideoElement) return playerTarget(sibling);
  if (!link && /^\/(?:[\w.]+\/)?(?:reels?|tv)\/[\w-]+\/?$/.test(location.pathname)) {
    const box = img.getBoundingClientRect();
    const players = img.closest('article, [role="dialog"], main')?.querySelectorAll('video') ?? [];
    for (const player of players) {
      const rect = player.getBoundingClientRect();
      const x = box.left + box.width / 2, y = box.top + box.height / 2;
      if (x >= rect.left && x < rect.right && y >= rect.top && y < rect.bottom) return playerTarget(player);
    }
    return { kind: 'unavailable', reason: 'Start the reel and verify it from the player.' };
  }
}

export function resolveTarget(el: MediaEl): Target {
  if (el instanceof HTMLVideoElement) return playerTarget(el);
  const src = el.currentSrc || el.src || (el instanceof HTMLAudioElement ? el.querySelector('source')?.src : '');
  if (el instanceof HTMLImageElement) {
    if (src && /\.(mp4|webm|mov)(?:[?#]|$)/i.test(src))
      return { kind: 'file', mediaType: 'video', url: src };
    const preview = previewTarget(el);
    if (preview) return preview;
  }
  if (!src || !/^https?:/i.test(src))
    return { kind: 'unavailable', reason: 'No downloadable file is available. Open the media or upload its file in the console.' };
  return { kind: 'file', mediaType: el instanceof HTMLAudioElement ? 'audio' : 'image', url: src };
}

/** Record only the selected player's tracks. Chrome serializes extension messages as JSON. */
export async function captureSample(player: HTMLVideoElement) {
  if (player.paused || player.readyState < 2) throw new Error('Play the video, then click Verify playback again.');
  const video = player as HTMLVideoElement & { captureStream?: () => MediaStream };
  if (!video.captureStream || typeof MediaRecorder === 'undefined')
    throw new Error('This browser cannot record playback. Upload the original video in the console.');
  const stream = video.captureStream();
  try {
    const track = stream.getVideoTracks()[0];
    if (!track || track.muted) throw new Error('This player does not expose readable video. Upload the original clip.');
    const mime = ['video/mp4', 'video/webm'].find(type => MediaRecorder.isTypeSupported(type));
    if (!mime) throw new Error('This browser has no supported video recorder.');
    const recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 4_000_000 });
    const start = player.currentTime;
    const src = player.currentSrc;
    const page = location.href;
    const blob = await new Promise<Blob>((resolve, reject) => {
      const chunks: Blob[] = [];
      let size = 0;
      let invalid = false;
      const stop = () => { if (recorder.state !== 'inactive') recorder.stop(); };
      const abort = () => { invalid = true; stop(); };
      const interrupted = ['seeking', 'emptied', 'waiting', 'stalled'];
      const cleanup = () => {
        clearTimeout(timer);
        interrupted.forEach(name => player.removeEventListener(name, abort));
        player.removeEventListener('pause', stop);
        player.removeEventListener('ended', stop);
        track.removeEventListener('mute', abort);
      };
      const timer = setTimeout(stop, 8000);
      interrupted.forEach(name => player.addEventListener(name, abort));
      player.addEventListener('pause', stop);
      player.addEventListener('ended', stop);
      track.addEventListener('mute', abort);
      recorder.ondataavailable = ({ data }) => {
        size += data.size;
        if (size > 12 * 1024 * 1024) abort();
        else chunks.push(data);
      };
      recorder.onerror = () => { cleanup(); reject(new Error('Playback recording failed. Upload the original clip.')); };
      recorder.onstop = () => {
        cleanup();
        if (invalid || !size || player.currentSrc !== src || location.href !== page || player.currentTime - start < 0.25)
          reject(new Error('Playback changed or stalled. Play the clip and try again.'));
        else resolve(new Blob(chunks, { type: mime }));
      };
      try { recorder.start(500); } catch (error) { cleanup(); reject(error); }
    });
    const base64 = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(new Error('Could not read the recorded video.'));
      reader.onload = () => resolve(String(reader.result).split(',')[1]);
      reader.readAsDataURL(blob);
    });
    return { base64, mime };
  } finally {
    stream.getTracks().forEach(track => track.stop());
  }
}
