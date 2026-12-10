import { Upload } from "lucide-react";
import { useRef } from "react";
import { Button, Card } from "./Ui";

export function UploadZone({ onFile }: { onFile: (file: File) => void }) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  return (
    <Card className="border-dashed text-center">
      <input
        ref={inputRef}
        type="file"
        accept=".npz"
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file) {
            onFile(file);
          }
        }}
      />
      <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-lg bg-teal-300/15 text-teal-300">
        <Upload size={22} />
      </div>
      <p className="mt-3 font-medium text-white">Upload processed dataset</p>
      <p className="mt-1 text-sm text-slate-400">Drop-in support starts with `.npz` files produced by the existing preprocessing pipeline.</p>
      <Button className="mt-4" onClick={() => inputRef.current?.click()}>
        Choose file
      </Button>
    </Card>
  );
}
