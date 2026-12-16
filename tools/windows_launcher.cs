using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("MixArc")]
[assembly: System.Reflection.AssemblyProduct("MixArc")]

internal static class WindowsLauncher
{
    private const string AppUrl = "http://127.0.0.1:8770/";
    private static readonly string LauncherDirectory = AppDomain.CurrentDomain.BaseDirectory;
    private static readonly string LogPath = Path.Combine(LauncherDirectory, "server.log");

    [STAThread]
    private static void Main()
    {
        try
        {
            Launch();
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "MixArc", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private static void Launch()
    {
        // Serialize startup so repeated clicks reuse the same local server.
        using (var startup = new Mutex(false, @"Local\MixArc.WindowsLauncher.8770"))
        using (var server = new Process())
        {
            TextWriter log = null;
            try
            {
                try
                {
                    if (!startup.WaitOne(TimeSpan.FromSeconds(65)))
                        throw new InvalidOperationException("MixArc is still starting. See " + LogPath);
                }
                catch (AbandonedMutexException)
                {
                    // The previous launcher exited during startup. Check the server again.
                }

                try
                {
                    if (!IsMixArcReady())
                    {
                        log = TextWriter.Synchronized(new StreamWriter(LogPath, false) { AutoFlush = true });
                        StartServer(server, log);
                    }
                }
                finally
                {
                    startup.ReleaseMutex();
                }

                try
                {
                    using (Process.Start(new ProcessStartInfo(AppUrl) { UseShellExecute = true })) { }
                }
                catch (Exception error)
                {
                    MessageBox.Show("Open " + AppUrl + " in your browser.\n\n" + error.Message, "MixArc",
                        MessageBoxButtons.OK, MessageBoxIcon.Error);
                }

                if (log != null)
                    server.WaitForExit();
            }
            finally
            {
                if (log != null)
                    log.Dispose();
            }
        }
    }

    private static bool IsMixArcReady()
    {
        var request = (HttpWebRequest)WebRequest.Create(AppUrl + "manifest.webmanifest");
        request.Proxy = null;
        request.AllowAutoRedirect = false;
        request.Timeout = 500;
        request.ReadWriteTimeout = 500;
        try
        {
            using (var response = request.GetResponse())
            using (var reader = new StreamReader(response.GetResponseStream()))
                return Regex.IsMatch(reader.ReadToEnd(), "\"name\"\\s*:\\s*\"MixArc\"");
        }
        catch (WebException error)
        {
            if (error.Response != null)
                error.Response.Close();
            return false;
        }
        catch (IOException)
        {
            return false;
        }
    }

    private static void StartServer(Process server, TextWriter log)
    {
        string project = Path.GetFullPath(Path.Combine(LauncherDirectory, "..", ".."));
        string python = File.ReadAllText(Path.Combine(LauncherDirectory, "python-path.txt")).Trim();
        var info = new ProcessStartInfo(python, "-u tools/serve_web.py --no-browser")
        {
            WorkingDirectory = project,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        info.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        info.StandardOutputEncoding = System.Text.Encoding.UTF8;
        info.StandardErrorEncoding = System.Text.Encoding.UTF8;

        server.StartInfo = info;
        server.OutputDataReceived += (sender, output) => WriteOutput(log, output);
        server.ErrorDataReceived += (sender, output) => WriteOutput(log, output);
        server.Start();
        server.BeginOutputReadLine();
        server.BeginErrorReadLine();

        var timer = Stopwatch.StartNew();
        while (timer.Elapsed < TimeSpan.FromSeconds(60) && !server.WaitForExit(250))
        {
            if (IsMixArcReady())
                return;
        }

        if (!server.HasExited)
            server.Kill();
        server.WaitForExit();
        throw new InvalidOperationException("MixArc did not start. See " + LogPath);
    }

    private static void WriteOutput(TextWriter log, DataReceivedEventArgs output)
    {
        if (output.Data != null)
            log.WriteLine(output.Data);
    }
}
