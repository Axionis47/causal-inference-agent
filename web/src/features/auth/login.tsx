import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { useNavigate } from "@tanstack/react-router";
import { ArrowRight, LockKeyhole, LoaderCircle } from "lucide-react";
import { api, queryClient } from "@/lib/api/client";
import { Brand } from "@/components/brand";
import { Button } from "@/components/ui/button";
import { InputField } from "@/components/ui/input";
import { ErrorMessage } from "@/components/feedback";
import "./login.css";

const schema = z.object({
  email: z.email("Enter a valid email address."),
  password: z.string().min(1, "Enter your password."),
});
type Values = z.infer<typeof schema>;

export default function LoginPage() {
  const navigate = useNavigate();
  const form = useForm<Values>({
    resolver: zodResolver(schema),
    defaultValues: { email: "", password: "" },
  });
  const login = api.useMutation("post", "/api/auth/login", {
    onSuccess: async () => {
      queryClient.clear();
      await navigate({ to: "/datasets", search: { page: 1, search: "" } });
    },
  });
  return (
    <main className="login-page">
      <section className="login-story" aria-label="About the workspace">
        <Brand />
        <div className="login-story-copy">
          <div className="eyebrow">A workspace for causal inquiry</div>
          <h2 className="login-title">
            Good questions.
            <br />
            <span>Grounded in data.</span>
          </h2>
          <p className="subtext max-w-sm">
            Keep your source data intact.
            <br />
            Inspect the evidence, one dataset at a time.
          </p>
          <div className="terminal-art" aria-hidden="true">
            <div className="text-muted-foreground">// the starting point</div>
            <div>source.csv</div>
            <div>&nbsp; └─ saved version</div>
            <div>&nbsp;&nbsp;&nbsp;&nbsp; └─ rows + columns</div>
          </div>
        </div>
        <div className="login-story-copy eyebrow">CAUSAL / DATA WORKSPACE</div>
      </section>
      <section className="login-form-wrap" aria-labelledby="login-heading">
        <div className="login-form">
          <LockKeyhole size={22} className="text-primary" aria-hidden="true" />
          <h1 id="login-heading">Log in to your workspace</h1>
          <p className="subtext">Your datasets, right where you left them.</p>
          <form onSubmit={form.handleSubmit((body) => login.mutate({ body }))} noValidate>
            <InputField
              id="email"
              label="Email address"
              type="email"
              spellCheck={false}
              autoComplete="username"
              placeholder="you@example.com"
              {...form.register("email")}
              error={form.formState.errors.email?.message}
            />
            <InputField
              id="password"
              label="Password"
              type="password"
              autoComplete="current-password"
              {...form.register("password")}
              error={form.formState.errors.password?.message}
            />
            {login.error ? <ErrorMessage error={login.error} /> : null}
            <Button type="submit" className="w-full mt-6" size="lg" disabled={login.isPending}>
              {login.isPending ? (
                <LoaderCircle className="animate-spin" aria-hidden="true" />
              ) : null}
              {login.isPending ? "Logging in…" : "Log in"}
              <ArrowRight size={16} aria-hidden="true" />
            </Button>
          </form>
          <div className="login-footer">
            Private access. Use the account provided by your workspace owner.
          </div>
        </div>
      </section>
    </main>
  );
}
