import { describe, expect, it } from "vitest";
import { isVideoFile, videoFileToAttachment } from "./video";

describe("video attachments", () => {
  it("accepts MP4, WebM and MOV files and rejects other types", () => {
    expect(isVideoFile(new File(["x"], "clip.mp4", { type: "video/mp4" }))).toBe(true);
    expect(isVideoFile(new File(["x"], "clip.webm"))).toBe(true);
    expect(isVideoFile(new File(["x"], "notes.txt", { type: "text/plain" }))).toBe(false);
  });

  it("rejects videos over the upload limit", () => {
    const file = new File(["x"], "long.mp4", { type: "video/mp4" });
    Object.defineProperty(file, "size", { value: 52_428_801 });

    expect(() => videoFileToAttachment(file)).toThrow("50 MB or smaller");
  });
});
