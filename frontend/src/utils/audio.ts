import type { Attachment } from "../types";

const MAX_AUDIO_BYTES = 2_000_000;
const WAV_TYPES = new Set(["audio/wav", "audio/x-wav", "audio/wave"]);

export function isAudioFile(file: File): boolean {
  return WAV_TYPES.has(file.type) || file.name.toLowerCase().endsWith(".wav");
}

export async function audioFileToAttachment(file: File): Promise<Attachment> {
  if (!isAudioFile(file)) throw new Error("Only WAV audio files can be attached.");
  if (file.size > MAX_AUDIO_BYTES) throw new Error("Audio clips must be 2 MB or smaller.");
  const url = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error("Could not read that audio file."));
    reader.readAsDataURL(file);
  });
  return { kind: "audio", name: file.name, url };
}
