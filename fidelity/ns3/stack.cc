// One shaped link in ns-3, printed as JSON: idle round trip, bulk goodput, loss.
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <cstdio>

using namespace ns3;

int
main(int argc, char* argv[])
{
    double rate = 1e7, delay = 20, loss = 0;
    bool udp = false;
    CommandLine cmd;
    cmd.AddValue("rate", "bit/s", rate);
    cmd.AddValue("delay", "one-way delay in ms", delay);
    cmd.AddValue("loss", "packet error rate towards the sink", loss);
    cmd.AddValue("udp", "saturating UDP instead of TCP", udp);
    cmd.Parse(argc, argv);

    double bdp = rate * delay * 2 / 1000 / 8 / 1514;
    uint32_t queue = static_cast<uint32_t>(std::max(2 * bdp, 30.0)) + 10;
    Config::SetDefault("ns3::TcpL4Protocol::SocketType", StringValue("ns3::TcpCubic"));
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(1448));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(4 << 20));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(6 << 20));
    Config::SetDefault("ns3::TcpSocket::InitialCwnd", UintegerValue(10));

    NodeContainer nodes(2);
    PointToPointHelper link;
    link.SetDeviceAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>(rate))));
    link.SetChannelAttribute("Delay", TimeValue(MicroSeconds(delay * 1000)));
    link.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize(QueueSizeUnit::PACKETS, queue)));
    NetDeviceContainer devices = link.Install(nodes);
    if (loss > 0)
    {
        auto error = CreateObject<RateErrorModel>();
        error->SetUnit(RateErrorModel::ERROR_UNIT_PACKET);
        error->SetRate(loss);
        devices.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(error));
    }
    InternetStackHelper().Install(nodes);
    Ipv4AddressHelper address("10.1.1.0", "255.255.255.0");
    Ipv4InterfaceContainer faces = address.Assign(devices);

    double warm = delay > 100 ? 9 : 3, stop = delay > 100 ? 130 : 30;
    std::string factory = udp ? "ns3::UdpSocketFactory" : "ns3::TcpSocketFactory";
    PacketSinkHelper sinkHelper(factory, InetSocketAddress(Ipv4Address::GetAny(), 9));
    auto sink = DynamicCast<PacketSink>(sinkHelper.Install(nodes.Get(1)).Get(0));
    ApplicationContainer source;
    if (udp)
    {
        OnOffHelper sender(factory, InetSocketAddress(faces.GetAddress(1), 9));
        sender.SetConstantRate(DataRate(static_cast<uint64_t>(rate * 200 / 230)), 200);
        source = sender.Install(nodes.Get(0));
        stop = 120;
    }
    else
    {
        BulkSendHelper sender(factory, InetSocketAddress(faces.GetAddress(1), 9));
        source = sender.Install(nodes.Get(0));
    }
    source.Start(Seconds(0.1));
    source.Stop(Seconds(stop));
    uint64_t before = 0;
    Simulator::Schedule(Seconds(warm), [&] { before = sink->GetTotalRx(); });
    Simulator::Stop(Seconds(stop));
    Simulator::Run();
    double goodput = (sink->GetTotalRx() - before) * 8.0 / (stop - warm) / 1e6;
    std::printf("{\"goodput\": %.6f}\n", goodput);
    Simulator::Destroy();
    return 0;
}
