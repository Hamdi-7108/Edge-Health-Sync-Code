import { Card, Input, PageHeader, Select } from "../components/Ui";

export function SettingsPage() {
  return (
    <>
      <PageHeader eyebrow="Preferences" title="Settings" description="Local frontend preferences for API connection, theme, and default experiment values." />
      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <h2 className="mb-4 font-medium text-white">Appearance</h2>
          <Select defaultValue="dark"><option value="dark">Dark</option><option value="system">System</option></Select>
        </Card>
        <Card>
          <h2 className="mb-4 font-medium text-white">Backend</h2>
          <Input defaultValue={import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000"} />
        </Card>
        <Card>
          <h2 className="mb-4 font-medium text-white">Defaults</h2>
          <div className="space-y-3">
            <Input defaultValue="data/processed/dummy/dummy_processed.npz" />
            <Input type="number" defaultValue={5} />
            <Input type="number" defaultValue={64} />
          </div>
        </Card>
        <Card>
          <h2 className="mb-4 font-medium text-white">Export</h2>
          <div className="rounded-md border border-line bg-white/5 p-4 text-sm text-slate-400">Settings export can persist a JSON profile once authentication/storage is introduced.</div>
        </Card>
      </div>
    </>
  );
}
