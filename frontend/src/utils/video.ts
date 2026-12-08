import { responseError } from "../lib/api";
import type { Attachment } from "../types";

const MAX_VIDEO_BYTES = 52_428_800;
const VIDEO_TYPES = new Set(["video/mp4", "video/webm", "video/quicktime"]);

export function isVideoFile(file: File): boolean {
  return VIDEO_TYPES.has(file.type) || /\.(mp4|webm|mov)$/i.test(file.name);
}

export function videoFileToAttachment(file: File): Attachment {
  if (!isVideoFile(file)) throw new Error("Only MP4, WebM or MOV videos can be attached.");
  if (file.size > MAX_VIDEO_BYTES) throw new Error("Videos must be 50 MB or smaller.");
  return { kind: "video", name: file.name, url: "", file };
}

export async function uploadVideo(file: File, signal: AbortSignal): Promise<string> {
  const response = await fetch("/v1/uploads/video", {
    method: "POST",
    headers: { "Content-Type": file.type || "video/mp4" },
    body: file,
    signal
  });
  if (!response.ok) throw await responseError(response);
  return ((await response.json()) as { id: string }).id;
}
