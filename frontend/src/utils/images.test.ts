import { describe, expect, it } from "vitest";
import { imageFileToDataUrl } from "./images";

describe("imageFileToDataUrl", () => {
  it("rejects non-image files before decoding them", async () => {
    const file = new File(["hello"], "notes.txt", { type: "text/plain" });

    await expect(imageFileToDataUrl(file)).rejects.toThrow("Only image files can be attached.");
  });
});
