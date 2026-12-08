import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, ClipboardEvent, DragEvent, KeyboardEvent } from "react";
import { ArrowUp, AudioLines, Paperclip, Square, X } from "lucide-react";
import type { Attachment } from "../types";
import { audioFileToAttachment, isAudioFile } from "../utils/audio";
import { imageFileToDataUrl } from "../utils/images";

const MAX_ATTACHMENTS = 4;
const IMAGE_ACCEPT = "image/png,image/jpeg,image/webp,image/gif";
const AUDIO_ACCEPT = "audio/wav,audio/x-wav,.wav";

interface ComposerProps {
  disabled: boolean;
  isGenerating: boolean;
  isCancelling: boolean;
  supportsImages: boolean;
  supportsAudio: boolean;
  onSend: (message: string, attachments: Attachment[]) => boolean;
  onStop: () => void;
}

export function Composer({
  disabled,
  isGenerating,
  isCancelling,
  supportsImages,
  supportsAudio,
  onSend,
  onStop
}: ComposerProps) {
  const [value, setValue] = useState("");
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [attachError, setAttachError] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const attachable = supportsImages || supportsAudio;
  const accept = [supportsImages && IMAGE_ACCEPT, supportsAudio && AUDIO_ACCEPT].filter(Boolean).join(",");

  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
  }, [value]);

  async function toAttachment(file: File): Promise<Attachment> {
    if (isAudioFile(file)) {
      if (!supportsAudio) throw new Error("The active model does not accept audio.");
      return audioFileToAttachment(file);
    }
    if (!supportsImages) throw new Error("The active model does not accept images.");
    return { kind: "image", name: file.name, url: await imageFileToDataUrl(file) };
  }

  async function addFiles(files: File[]) {
    const room = MAX_ATTACHMENTS - attachments.length;
    if (files.length > room) setAttachError(`You can attach up to ${MAX_ATTACHMENTS} files per message.`);
    try {
      const added = await Promise.all(files.slice(0, Math.max(room, 0)).map(toAttachment));
      setAttachments((current) => [...current, ...added].slice(0, MAX_ATTACHMENTS));
      if (added.length === files.length) setAttachError("");
    } catch (error) {
      setAttachError(error instanceof Error ? error.message : "Could not attach that file.");
    }
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    void addFiles(Array.from(event.target.files ?? []));
    event.target.value = "";
  }

  function handlePaste(event: ClipboardEvent<HTMLTextAreaElement>) {
    if (!supportsImages) return;
    const pasted = Array.from(event.clipboardData.files).filter((file) => file.type.startsWith("image/"));
    if (pasted.length === 0) return;
    event.preventDefault();
    void addFiles(pasted);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    if (!attachable) return;
    event.preventDefault();
    void addFiles(Array.from(event.dataTransfer.files));
  }

  function submit() {
    if (disabled || isGenerating || (!value.trim() && attachments.length === 0)) return;
    if (onSend(value, attachments)) {
      setValue("");
      setAttachments([]);
      setAttachError("");
      if (textareaRef.current) textareaRef.current.style.height = "auto";
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <div className="composer-wrap">
      {attachments.length > 0 && (
        <div className="attachment-list">
          {attachments.map((item, index) => (
            <div className="attachment-chip" key={index}>
              {item.kind === "image" ? (
                <img src={item.url} alt={`Attachment ${index + 1}`} />
              ) : (
                <span className="attachment-name">
                  <AudioLines size={14} aria-hidden="true" /> {item.name}
                </span>
              )}
              <button
                type="button"
                aria-label={`Remove attachment ${index + 1}`}
                onClick={() => setAttachments(attachments.filter((_, position) => position !== index))}
              >
                <X size={12} />
              </button>
            </div>
          ))}
        </div>
      )}
      <div
        className={`composer ${disabled ? "composer--disabled" : ""}`}
        onDragOver={(event) => attachable && event.preventDefault()}
        onDrop={handleDrop}
      >
        <textarea
          ref={textareaRef}
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={handleKeyDown}
          onPaste={handlePaste}
          placeholder={disabled ? "Connect to start chatting…" : "Write your next thought…"}
          aria-label="Message"
          rows={1}
          disabled={disabled}
        />
        <input
          ref={fileInputRef}
          type="file"
          accept={accept}
          multiple
          hidden
          onChange={handleFileChange}
        />
        <button
          className="attach-button"
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={disabled || isGenerating || !attachable || attachments.length >= MAX_ATTACHMENTS}
          aria-label="Attach file"
          title={attachable ? "Attach image or WAV audio" : "The active model does not accept attachments"}
        >
          <Paperclip size={18} />
        </button>
        <button
          className={`send-button ${isGenerating ? "send-button--stop" : ""}`}
          type="button"
          onClick={isGenerating ? onStop : submit}
          disabled={disabled || isCancelling || (!isGenerating && !value.trim() && attachments.length === 0)}
          aria-label={isGenerating ? (isCancelling ? "Stopping generation" : "Stop generation") : "Send message"}
          title={isGenerating ? (isCancelling ? "Stopping…" : "Stop generation") : "Send message"}
        >
          {isCancelling
            ? <span className="send-pulse" />
            : isGenerating
              ? <Square size={14} fill="currentColor" />
              : <ArrowUp size={20} strokeWidth={2.5} />}
        </button>
      </div>
      {(isCancelling || isGenerating) && (
        <p className="composer-hint">
          {isCancelling
            ? "Stopping the model…"
            : "The model is thinking · Select stop to cancel"}
        </p>
      )}
      {attachError && (
        <p className="composer-hint" role="alert">{attachError}</p>
      )}
    </div>
  );
}
