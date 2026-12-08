import { describe, expect, it } from "vitest";
import { audioFileToAttachment, isAudioFile } from "./audio";

describe("audioFileToAttachment", () => {
  it("rejects files that are not WAV audio", async () => {
    const file = new File(["hello"], "notes.txt", { type: "text/plain" });

    await expect(audioFileToAttachment(file)).rejects.toThrow("Only WAV audio files");
  });

  it("rejects clips over the size limit before reading them", async () => {
    const file = new File([new Uint8Array(2_000_001)], "long.wav", { type: "audio/wav" });

    expect(isAudioFile(file)).toBe(true);
    await expect(audioFileToAttachment(file)).rejects.toThrow("2 MB or smaller");
  });
});
